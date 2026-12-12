"""Optional real SIESTA/WorkChain check in the independent pytest profile."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

EXECUTABLE = os.environ.get('SIESTA_TEST_EXECUTABLE')
pytestmark = pytest.mark.skipif(not EXECUTABLE, reason='Set SIESTA_TEST_EXECUTABLE for native validation')


@pytest.mark.parametrize('pseudo_format', ['psf', 'psml'])
def test_serial_and_two_rank_workchains(aiida_localhost, generate_structure, pseudo_format):
    from aiida import orm
    from aiida.engine import run_get_node
    from aiida.plugins import DataFactory
    from aiida_siesta.workflows.base import SiestaBaseWorkChain

    executable = Path(EXECUTABLE)
    aiida_localhost.set_mpirun_command([str(executable.parent / 'mpirun'), '-np', '{tot_num_mpiprocs}'])
    aiida_localhost.set_default_mpiprocs_per_machine(1)
    code = orm.InstalledCode(
        computer=aiida_localhost, filepath_executable=str(executable),
        default_calc_job_plugin='siesta.siesta', label=f'native-siesta-{pseudo_format}',
    ).store()
    structure = generate_structure()
    pseudo_path = Path(__file__).parents[1] / f'fixtures/pseudos/Si.{pseudo_format}'
    pseudo = DataFactory(f'pseudo.{pseudo_format}')(pseudo_path)
    kpoints = orm.KpointsData()
    kpoints.set_kpoints_mesh([2, 2, 2])
    records = []
    for ranks in (1, 2):
        builder = SiestaBaseWorkChain.get_builder()
        builder.code = code
        builder.structure = structure
        builder.pseudos = {'Si': pseudo, 'SiDiff': pseudo}
        builder.kpoints = kpoints
        builder.basis = orm.Dict({'pao-basis-size': 'SZ', 'pao-energy-shift': '100 meV'})
        builder.parameters = orm.Dict({
            'xc-functional': 'LDA', 'xc-authors': 'CA' if pseudo_format == 'psf' else 'PW92',
            'mesh-cutoff': '100 Ry', 'max-scf-iterations': 100,
            'scf-dm-tolerance': 1.e-4, 'electronic-temperature': '25 meV',
            'solution-method': 'diagon', 'write-forces': True,
        })
        builder.options = orm.Dict({
            'resources': {'num_machines': 1, 'num_mpiprocs_per_machine': ranks},
            'max_wallclock_seconds': 300, 'withmpi': True,
        })
        results, node = run_get_node(builder)
        assert node.is_finished_ok, (node.exit_status, node.exit_message)
        parameters = results['output_parameters'].get_dict()
        assert np.isfinite(parameters['E_KS'])
        assert parameters['E_KS_units'] == 'eV'
        forces = results['forces_and_stress'].get_array('forces')
        assert forces.shape == (2, 3) and np.isfinite(forces).all()
        record = {'ranks': ranks, 'workchain_uuid': node.uuid, 'parameters': parameters, 'forces': forces.tolist()}
        records.append(record)
        report = os.environ.get('SIESTA_TEST_REPORT')
        if report:
            destination = Path(report) / f'{pseudo_format}-{ranks}'
            destination.mkdir(parents=True, exist_ok=True)
            (destination / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
            calculation = next(n for n in node.called_descendants if isinstance(n, orm.CalcJobNode))
            for filename in ('aiida.fdf', 'aiida.out', 'aiida.xml', '_scheduler-stderr.txt'):
                try:
                    repository = calculation.base.repository if filename == 'aiida.fdf' else calculation.outputs.retrieved.base.repository
                    content = repository.get_object_content(filename)
                except (FileNotFoundError, AttributeError):
                    continue
                (destination / filename).write_text(content)
    np.testing.assert_allclose(records[0]['parameters']['E_KS'], records[1]['parameters']['E_KS'], atol=1.e-7, rtol=0)
    np.testing.assert_allclose(records[0]['forces'], records[1]['forces'], atol=1.e-7, rtol=0)
