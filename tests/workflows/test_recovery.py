"""Walltime recognition, checkpoint identity and independent restart budgets."""
import io
import struct

import pytest
from aiida import orm
from aiida.common import LinkType
from aiida.engine.utils import instantiate_process
from aiida.manage import get_manager
from ase.units import Bohr
from plumpy import ProcessState

from aiida_siesta.calculations.siesta import SiestaCalculation
from aiida_siesta.parsers.siesta import SiestaParser
from aiida_siesta.workflows.check_dm import check_dm
from aiida_siesta.workflows.recovery import SiestaRecoveryWorkChain


XV = '4 0 0 0 0 0\n0 5 0 0 0 0\n0 0 6 0 0 0\n2\n1 14 0 0 0 0 0 0\n2 14 1 2 3 0 0 0\n'
TIMEOUT = SiestaCalculation.exit_codes.SIESTA_OUT_OF_TIME.status
HARD_LIMIT = SiestaCalculation.exit_codes.ERROR_SCHEDULER_OUT_OF_WALLTIME.status


@pytest.fixture
def child(fixture_localhost, generate_structure, tmp_path):
    def make(*, status=None, files=None, state=ProcessState.FINISHED, parameters=None, caller=None):
        node = orm.CalcJobNode(computer=fixture_localhost, process_type='aiida.calculations:siesta.siesta')
        node.set_option('walltime_recovery', True)
        node.set_option('prefix', 'aiida')
        node.set_option('output_filename', 'aiida.out')
        node.base.links.add_incoming(generate_structure().store(), LinkType.INPUT_CALC, 'structure')
        params = parameters if parameters is not None else orm.Dict({'md-type-of-run': 'CG'})
        node.base.links.add_incoming(params.store(), LinkType.INPUT_CALC, 'parameters')
        if caller is not None:
            node.base.links.add_incoming(caller, LinkType.CALL_CALC, f'iteration_{len(caller.called) + 1}')
        node.store()
        folder = orm.FolderData()
        for name, data in (files or {}).items():
            folder.base.repository.put_object_from_filelike(io.BytesIO(data.encode()), name)
        folder.base.links.add_incoming(node, LinkType.CREATE, 'retrieved')
        folder.store()
        remote = orm.RemoteData(computer=fixture_localhost, remote_path=str(tmp_path))
        remote.base.links.add_incoming(node, LinkType.CREATE, 'remote_folder')
        remote.store()
        node.set_process_state(state)
        if status is not None:
            node.set_exit_status(status)
        return node
    return make


@pytest.mark.parametrize('scheduler,xv,expected', [
    (None, XV, True), (HARD_LIMIT, XV, True), (HARD_LIMIT, None, False),
    (HARD_LIMIT, XV[:-7], False), (HARD_LIMIT, XV.replace('2 14 1', '1 14 1'), False),
    (HARD_LIMIT, XV.replace('4 0 0', 'nan 0 0'), False),
])
def test_partial_xml_and_xv(child, scheduler, xv, expected):
    files = {'aiida.xml': '<cml><module>', 'MESSAGES': 'WARNING: SCF_NOT_CONV\nFATAL: OUT_OF_TIME: Time is up.'}
    if xv is not None:
        files['aiida.XV'] = xv
    node = child(status=scheduler, files=files)
    parser = SiestaParser(node)
    assert parser.parse().status == (scheduler or TIMEOUT)
    assert ('checkpoint_structure' in parser.outputs) is expected
    if expected:
        geometry = parser.outputs.checkpoint_structure
        assert geometry.sites[-1].kind_name == 'SiDiff'
        assert geometry.pbc == node.inputs.structure.pbc
        assert geometry.cell[2][2] == pytest.approx(6 * Bohr)
        assert geometry.sites[-1].position == pytest.approx([i * Bohr for i in (1, 2, 3)])


def test_other_scheduler_error_wins(child):
    code = SiestaCalculation.exit_codes.ERROR_SCHEDULER_OUT_OF_MEMORY.status
    parser = SiestaParser(child(status=code, files={'aiida.xml': '<cml>', 'MESSAGES': 'FATAL: OUT_OF_TIME: Time is up.'}))
    assert parser.parse().status == code
    assert not parser.outputs


def test_dm_record_lengths(tmp_path):
    def record(data):
        marker = struct.pack('<i', len(data))
        return marker + data + marker
    data = b''.join(record(b) for b in [
        struct.pack('<2i', 1, 1), struct.pack('<i', 1), struct.pack('<i', 1), struct.pack('<d', 0.5),
    ])
    path = tmp_path / 'test.DM'
    path.write_bytes(data)
    with path.open('rb') as handle:
        check_dm(handle)
    path.write_bytes(data[:-4])
    with path.open('rb') as handle, pytest.raises(ValueError, match='incomplete'):
        check_dm(handle)


@pytest.fixture
def workflow(fixture_code, generate_structure, generate_psml_data):
    pseudo = generate_psml_data('Si')
    process = instantiate_process(get_manager().get_runner(), SiestaRecoveryWorkChain,
        code=fixture_code('siesta.siesta'), structure=generate_structure(), parameters=orm.Dict({}),
        pseudos={'Si': pseudo, 'SiDiff': pseudo}, options=orm.Dict({
            'resources': {'num_machines': 1}, 'max_wallclock_seconds': 600,
        }))
    process.setup()
    process.prepare_inputs()
    process.ctx.iteration = 1
    return process


def test_five_retries_and_explicit_play(workflow, child, monkeypatch):
    def timeout():
        node = child(status=TIMEOUT)
        geometry = node.inputs.structure.clone()
        geometry.base.links.add_incoming(node, LinkType.CREATE, 'checkpoint_structure')
        geometry.store()
        return node

    pauses = []
    monkeypatch.setattr(workflow, 'pause', pauses.append)
    monkeypatch.setattr(workflow, 'submit', lambda *_a, **_k: timeout())
    monkeypatch.setattr('aiida_siesta.workflows.recovery.density_matrix_available', lambda node: True)
    workflow.ctx.children = [timeout()]
    for count in range(1, 6):
        workflow.inspect_walltime()
        previous = workflow.ctx.children[-1]
        assert not pauses
        state = workflow.retry_walltime()
        assert workflow.ctx.inputs.structure == previous.outputs.checkpoint_structure
        assert workflow.ctx.inputs.parent_calc_folder == previous.outputs.remote_folder
        assert workflow.ctx.walltime_restarts == count
        workflow.ctx.walltime_child = state['walltime_child']
    workflow.inspect_walltime()
    assert len(pauses) == 1
    assert workflow.ctx.iteration == 1
    assert workflow.ctx.walltime_restarts == 5
    # Only explicit play enters retry_walltime again.
    workflow.retry_walltime()
    assert workflow.ctx.walltime_restarts == 6


def test_unsafe_geometry_cannot_be_replayed(workflow, child, monkeypatch):
    pauses = []
    monkeypatch.setattr(workflow, 'pause', pauses.append)
    workflow.ctx.children = [child(status=HARD_LIMIT)]
    workflow.inspect_walltime()
    assert 'no complete XV' in pauses[0]
    assert workflow.retry_walltime() == workflow.exit_codes.ERROR_NO_CHECKPOINT
    assert workflow.ctx.walltime_restarts == 0


def test_excepted_and_killed(workflow, child, monkeypatch):
    pauses = []
    monkeypatch.setattr(workflow, 'pause', pauses.append)
    workflow.ctx.children = [child(state=ProcessState.EXCEPTED)]
    workflow.inspect_process()
    assert len(pauses) == 1
    workflow.ctx.children = [child(state=ProcessState.KILLED)]
    assert workflow.inspect_process() == workflow.exit_codes.ERROR_SUB_PROCESS_KILLED
    assert len(pauses) == 1


def test_unhandled_failure_pauses_first_attempt(workflow, child, monkeypatch):
    pauses = []
    monkeypatch.setattr(workflow, 'pause', pauses.append)
    workflow.ctx.children = [child(status=350)]
    workflow.inspect_walltime()
    assert not workflow.needs_walltime_restart()
    workflow.inspect_process()
    assert len(pauses) == 1 and workflow.ctx.walltime_restarts == 0


def test_scf_handler_has_independent_budget(workflow, child):
    node = child(status=SiestaCalculation.exit_codes.SCF_NOT_CONV.status)
    parameters = orm.Dict({'variable_geometry': False})
    parameters.base.links.add_incoming(node, LinkType.CREATE, 'output_parameters')
    parameters.store()
    workflow.ctx.children = [node]
    workflow.ctx.walltime_restarts = 4
    workflow.inspect_walltime()
    assert not workflow.needs_walltime_restart()
    workflow.inspect_process()
    assert workflow.ctx.inputs.parent_calc_folder == node.outputs.remote_folder
    assert workflow.ctx.walltime_restarts == 4
    assert workflow.ctx.iteration == 1 and not workflow.ctx.is_finished


def test_fallback_uses_latest_compatible_dm_and_current_xv(workflow, child, monkeypatch):
    params = orm.Dict({'md-type-of-run': 'CG'})

    def attempt(parameters, scale=1):
        node = child(status=TIMEOUT, parameters=parameters, caller=workflow.node)
        geom = node.inputs.structure.clone()
        geom.reset_sites_positions([(s.position[0] + 0.1 * len(workflow.node.called), *s.position[1:])
                                    for s in geom.sites])
        geom.reset_cell([[x * scale for x in row] for row in geom.cell])
        geom.base.links.add_incoming(node, LinkType.CREATE, 'checkpoint_structure')
        geom.store()
        return node

    oldest = attempt(params)
    donor = attempt(params)
    different_cell = attempt(params, scale=1.1)
    different_model = attempt(orm.Dict({'md-type-of-run': 'CG', 'spin': 'polarized'}))
    latest = attempt(params)
    available = {node.pk for node in (oldest, donor, different_cell, different_model)}
    monkeypatch.setattr('aiida_siesta.workflows.recovery.density_matrix_available', lambda n: n.pk in available)
    assert workflow.find_dm_donor(latest) == donor
    workflow.ctx.children = [latest]
    monkeypatch.setattr(workflow, 'submit', lambda *_a, **_k: latest)
    workflow.retry_walltime()
    assert workflow.ctx.inputs.structure == latest.outputs.checkpoint_structure
    assert workflow.ctx.inputs.structure.sites[0].position != donor.outputs.checkpoint_structure.sites[0].position
    assert workflow.ctx.inputs.parent_calc_folder == donor.outputs.remote_folder
    available.clear()
    workflow.retry_walltime()
    assert 'parent_calc_folder' not in workflow.ctx.inputs
    assert workflow.ctx.inputs.structure == latest.outputs.checkpoint_structure
