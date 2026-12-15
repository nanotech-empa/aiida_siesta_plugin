"""Recovery accepts only consistent native FLOS snapshots and verified SCFs."""
from io import BytesIO, StringIO

import numpy as np
import pytest
from aiida import orm

from aiida_siesta.utils.neb_checkpoint import assess_segment, barrier_history, profiles, verify_stdout


def records(values):
    rows = np.zeros((len(values), 3, 6))
    rows[:, :, 0] = [0, 1, 2]
    rows[:, :, 1] = [0, 1, 2]
    rows[:, :, 2] = values
    rows[:, 1, 5] = .125
    return rows


def test_window_counts_warmup_and_repeated_path_once():
    rows = records([[1, 3, 2]] * 7)
    before = barrier_history(rows, 7, 5, {}, .01)
    assert before['window_ev'] == [[2, 1], [2, 1]]
    assert not before['barrier_stable']
    replay = barrier_history(rows[:1], 7, 5, before, .01)
    assert replay['window_ev'] == before['window_ev'] and not replay['barrier_stable']
    after = barrier_history(rows[:2], 8, 5, before, .01)
    assert after['barrier_stable'] and after['ranges_ev'] == [0, 0]
    assert not barrier_history(rows[:2], 8, 5, before, None)['barrier_stable']
    unstable = records([[1, 3, 2], [1, 3, 1.8]])
    assert not barrier_history(unstable, 8, 5, before, .01)['barrier_stable']
    assert not barrier_history(rows[:2] + [0, 0, 1, 0, 0, 0], 8, 5, before, .01)['barrier_stable']
    with pytest.raises(ValueError, match='previous checkpoint'):
        barrier_history(rows[:2], 9, 5, before, .01)


def test_required_climbing_excludes_ordinary_profiles_and_missing_maxima():
    rows = records([[1, 3, 2]] * 5)
    assert barrier_history(rows, 5, 2, {}, .01, [[], [], [1], [1], [1]])['barrier_stable']
    gaps = barrier_history(rows, 5, 2, {}, .01, [[], [], [1], [], [1]])
    assert not gaps['barrier_stable'] and gaps['window_ev'] == [[2, 1]]


@pytest.mark.parametrize('delay,previous_step', [(0, None), (2, 2), (5, 9)])
def test_climbing_delay_and_global_counter(aiida_profile, delay, previous_step):
    from types import SimpleNamespace
    from aiida.common import AttributeDict
    from aiida_siesta.workflows.neb_recovery import SiestaNEBRecoveryWorkChain as Workflow

    port = Workflow.spec().inputs['climbing_after']
    assert port.validate(orm.Int(-1))
    assert not port.validate(orm.Int(delay))
    ctx = AttributeDict({'attempt': 0})
    if previous_step:
        ctx.decision = orm.Dict({'step': previous_step})
    proc = SimpleNamespace(ctx=ctx, inputs=AttributeDict({'climbing_after': orm.Int(delay)}))
    inputs = {'metadata': {'options': {}}, 'lua': {'parameters': orm.Dict({'k': 1}), 'retrieve_list': orm.List([])}}
    Workflow.configure_segment(proc, inputs)
    assert inputs['lua']['parameters'].get_dict() == {
        'k': 1, 'neb_iteration_offset': (previous_step or 1) - 1, 'neb_climbing_after': delay,
    }


def logs(energies):
    lines = []
    for index in [0, 2, 1]:
        lines += ['SCF cycle converged after 3 iterations', f'LUA/NEB evaluated image {index} energy {energies[index]}']
    lines += ['NEB: max F on image 1 =    0.12500, climbing = true']
    return '\n'.join(lines) + '\n'


@pytest.mark.parametrize('old,new,match', [
    ('SCF cycle converged after 3 iterations', 'SCF iteration', 'SCF'),
    ('image 0 energy 1', 'image 1 energy 1', 'misordered'),
    ('image 1 energy 3', 'image 1 energy 4', 'energies'),
    ('0.12500', '0.13500', 'forces'),
    ('climbing = true', 'climbing = true\nFATAL: SCF_NOT_CONV', 'SCF failure'),
])
def test_unverified_native_records(old, new, match):
    energy = [1, 3, 2]
    with pytest.raises(ValueError, match=match):
        verify_stdout(StringIO(logs(energy).replace(old, new)), records([energy]))


def test_checkpoint_uses_only_atomically_committed_cycle(aiida_profile):
    frames = []
    for x in (0., 1., 2.):
        s = orm.StructureData(cell=np.eye(3) * 8, pbc=(True,True,False))
        s.append_atom(symbols='Si', name='Si_A', position=(x, 0, 0))
        frames.append(s)
    path = orm.TrajectoryData(structurelist=frames)
    path.base.attributes.set('kinds', [k.get_raw() for k in s.kinds])
    energy = [1, 3, 2]
    buf = StringIO()
    np.savetxt(buf, records([energy])[0])
    checkpoint = 'FLOS-NEB-1 1 1 5 3 0\n0 1 1\n0 0 0\n1 1 3\n1.1 0 0\n2 1 2\n2 0 0\n'
    def evaluate(text, delay=None, stdout=None):
        folder = orm.FolderData()
        for name, value in {'NEB.checkpoint': text, 'NEB.results': buf.getvalue() + '0 0 1',
                            'aiida.out': stdout or logs(energy) + 'WARNING: SCF_NOT_CONV: before wall time exhaustion',
                            'image-1.xyz': 'partially overwritten'}.items():
            folder.base.repository.put_object_from_filelike(BytesIO(value.encode()), name)
        args = {} if delay is None else {'climbing_after': orm.Int(delay)}
        return assess_segment(folder, path, orm.Str('aiida.out'), **args)
    result = evaluate(checkpoint)
    assert result['status']['usable'] and not result['status']['native_converged']
    assert result['path'].get_array('positions')[1, 0, 0] == pytest.approx(1.1)
    assert tuple(result['path'].pbc) == (True, True, False)
    assert result['path'].symbols == ['Si_A']
    assert result['status']['climbing_images'] == []
    assert not evaluate(checkpoint, 2)['status']['usable']
    done = logs(energy) + 'LUA/NEB complete\n'
    early = checkpoint.replace('5 3 0', '5 3 1')
    assert not evaluate(early, 5, done)['status']['native_converged']
    assert evaluate(early, None, done)['status']['native_converged']
    immediate = early.replace('5 3 1', '0 3 1')
    status = evaluate(immediate, 0, done)['status']
    assert status['native_converged'] and status['climbing_images'] == [1]
    missing = evaluate(immediate, 0, done.replace('true', 'false'))['status']
    assert not missing['native_converged'] and 'no climbing image' in missing['reason']
    for broken in (checkpoint[:-7], checkpoint.replace('1 1 3', '1 1 9'),
                   checkpoint.replace('0 0 0\n1 1 3', '.1 0 0\n1 1 3')):
        refused = evaluate(broken)
        assert not refused['status']['usable'] and 'path' not in refused
    with pytest.raises(ValueError, match='ends before'):
        profiles(StringIO(buf.getvalue()), 3, 2)


def test_restart_budget_and_unhandled_failure(aiida_profile, monkeypatch):
    from types import SimpleNamespace
    from aiida.common import AttributeDict
    from aiida_siesta.calculations.siesta import SiestaCalculation
    from aiida_siesta.workflows import neb_recovery

    paused = []
    timeout = SiestaCalculation.exit_codes.SIESTA_OUT_OF_TIME.status
    job = SimpleNamespace(pk=52, is_failed=True, is_finished_ok=False, exit_status=timeout,
                          outputs=AttributeDict({'retrieved': orm.FolderData()}), get_option=lambda _: 'aiida.out')
    path = orm.TrajectoryData()
    decision = orm.Dict({'usable': True, 'native_converged': False, 'barrier_stable': False, 'step': 7})
    monkeypatch.setattr(neb_recovery, 'assess_segment', lambda *args, **kwargs: {'status': decision, 'path': path})
    proc = SimpleNamespace(inputs=AttributeDict({'starting_path': path, 'max_walltime_restarts': orm.Int(5)}),
                           ctx=AttributeDict({'neb_wk': job, 'attempt': 0, 'repeat': True, 'walltime_restarts': 0}),
                           out=lambda *args: None, pause=paused.append, report=lambda *_: None)
    for i in range(6):
        proc.ctx.attempt += 1
        neb_recovery.SiestaNEBRecoveryWorkChain.inspect_segment(proc)
        assert len(paused) == int(i == 5)
    assert 'one additional attempt' in paused[0]
    job.exit_status = SiestaCalculation.exit_codes.SCF_NOT_CONV.status
    job.exit_message = 'unconverged electronic calculation'
    neb_recovery.SiestaNEBRecoveryWorkChain.inspect_segment(proc)
    assert 'Inspect the report' in paused[-1]
    assert proc.ctx.walltime_restarts == 6
