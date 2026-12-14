"""Interactive SIESTA workflow with a separate budget for walltime interruptions."""
from pathlib import Path, PurePosixPath
import shlex

from aiida import orm
from aiida.common import AiidaException, LinkType
from aiida.engine import ToContext, while_
import numpy as np

from aiida_siesta.parsers.checkpoint import read_xv
from aiida_siesta.workflows import check_dm
from aiida_siesta.workflows.base import SiestaBaseWorkChain
from aiida_siesta.utils.tkdict import FDFDict


def nonnegative(value, _):
    if value.value < 0:
        return 'The restart limit must be nonnegative.'
    return None


def density_matrix_available(node):
    """Inspect the DM on the computer where this CalcJob ran."""
    remote = node.outputs.remote_folder
    name = node.get_option('prefix') + '.DM'
    if PurePosixPath(name).name != name:
        raise ValueError('invalid DM filename')
    path = PurePosixPath(remote.get_remote_path()) / name
    with remote.get_authinfo().get_transport() as transport:
        if not transport.isdir(remote.get_remote_path()):
            return False
        status, _, error = transport.exec_command_wait(
            f'python3 - {shlex.quote(str(path))}', stdin=Path(check_dm.__file__).read_text()
        )
    if status == 3:
        return False
    if status:
        raise ValueError(error.strip() or 'could not verify the density matrix')
    return True


def electronic_inputs(node):
    """An older initial guess must come from the same code, model, basis and sampling."""
    return {link.link_label: link.node.uuid
            for link in node.base.links.get_incoming(link_type=LinkType.INPUT_CALC).all()
            if link.link_label not in ('structure', 'parent_calc_folder')}


def compatible_geometry(source, target):
    """Compare the native donor geometry to the target, allowing ionic motion."""
    if 'checkpoint_structure' in source.outputs:
        donor = source.outputs.checkpoint_structure
    else:
        if 'retrieved' not in source.outputs:
            return False
        try:
            with source.outputs.retrieved.base.repository.open(source.get_option('prefix') + '.XV') as stream:
                donor = read_xv(stream, source.inputs.structure)
        except (FileNotFoundError, ValueError):
            return False
    return (donor.base.attributes.get('kinds') == target.base.attributes.get('kinds')
            and [s.kind_name for s in donor.sites] == [s.kind_name for s in target.sites]
            and donor.pbc == target.pbc
            and np.allclose(donor.cell, target.cell, rtol=0, atol=1.e-6))


class SiestaRecoveryWorkChain(SiestaBaseWorkChain):
    """Repeat walltime-limited calculations within each scientific restart iteration."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input('max_walltime_restarts', valid_type=orm.Int, default=lambda: orm.Int(5), validator=nonnegative)
        spec.inputs['on_unhandled_failure'].default = lambda: orm.Str('pause')
        spec.exit_code(405, 'ERROR_NO_CHECKPOINT', message='A safe walltime restart could not be prepared.')
        spec.outline(
            cls.preprocess, cls.setup, cls.prepare_inputs,
            while_(cls.should_run_process)(
                cls.run_process, cls.inspect_walltime,
                while_(cls.needs_walltime_restart)(cls.retry_walltime, cls.inspect_walltime),
                cls.inspect_process,
            ),
            cls.results, cls.postprocess,
        )

    def prepare_inputs(self):
        super().prepare_inputs()
        self.ctx.inputs.metadata['options']['walltime_recovery'] = True
        self.ctx.walltime_restarts = 0

    def inspect_walltime(self):
        # Keep the last CalcJob at the index expected by BaseRestartWorkChain.
        # All attempts retain distinct CALL links and immutable CalcJob inputs.
        if self.ctx.pop('recheck_dm', False):
            # Playing a transport/DM pause should recheck that file once.
            return
        if 'walltime_child' in self.ctx:
            self.ctx.children[-1] = self.ctx.pop('walltime_child')
        node = self.ctx.children[-1]
        codes = self.process_class.exit_codes
        self.ctx.walltime = node.is_failed and node.exit_status in (
            codes.ERROR_SCHEDULER_OUT_OF_WALLTIME.status, codes.SIESTA_OUT_OF_TIME.status,
        )
        if not self.ctx.walltime:
            return
        status = self.checkpoint_problem(node)
        if status:
            self.report(f'CalcJob<{node.pk}> {node.uuid}: {status}. Inspect the retrieved files and submit '
                        'with a selected structure. Playing this workflow will end it without submitting a job.')
            self.pause(status)
        elif self.ctx.walltime_restarts >= self.inputs.max_walltime_restarts.value:
            geometry = node.outputs.checkpoint_structure
            message = (f'Walltime retry limit ({self.inputs.max_walltime_restarts.value}) reached at CalcJob<{node.pk}>. '
                       f'Checkpoint StructureData<{geometry.pk}>. Play explicitly for one more attempt.')
            self.report(message)
            self.pause(message)

    def checkpoint_problem(self, node):
        """A new geometry optimization can start from XV. Molecular dynamics requires other state."""
        params = FDFDict(node.inputs.parameters.get_dict())
        mode = str(params.get('mdtypeofrun', 'CG')).lower()
        if (('lua' in node.inputs and 'script' in node.inputs.lua) or mode not in ('cg', 'broyden', 'fire') or
                any('zmatrix' in key.lower() for key in params)):
            return 'restart with XV alone is unsupported for these inputs'
        if 'checkpoint_structure' not in node.outputs:
            return 'no complete XV geometry matching the input species and site order'
        return None

    def needs_walltime_restart(self):
        return self.ctx.walltime

    def find_dm_donor(self, node):
        if 'remote_folder' in node.outputs and density_matrix_available(node):
            return node
        target = node.outputs.checkpoint_structure
        model = electronic_inputs(node)
        for previous in sorted(self.node.called, key=lambda child: child.pk, reverse=True):
            if (not isinstance(previous, orm.CalcJobNode) or previous.pk >= node.pk or
                    'remote_folder' not in previous.outputs or previous.computer.uuid != node.computer.uuid or
                    previous.get_option('prefix') != node.get_option('prefix') or electronic_inputs(previous) != model):
                continue
            if compatible_geometry(previous, target):
                try:
                    if density_matrix_available(previous):
                        return previous
                except (AiidaException, OSError, ValueError) as exc:
                    self.report(f'Skipping DM from earlier CalcJob<{previous.pk}>: {exc}')
        return None

    def retry_walltime(self):
        node = self.ctx.children[-1]
        if self.checkpoint_problem(node):
            return self.exit_codes.ERROR_NO_CHECKPOINT
        try:
            donor = self.find_dm_donor(node)
        except (AiidaException, OSError, ValueError) as exc:
            self.ctx.recheck_dm = True
            self.report(f'CalcJob<{node.pk}> {node.uuid}: {exc}. Inspect the work directory and play to retry.')
            self.pause(f'Cannot validate restart DM for CalcJob<{node.pk}>: {exc}')
            return None
        geometry = node.outputs.checkpoint_structure
        inputs = self.ctx.inputs
        inputs.structure = geometry
        if donor is not None:
            inputs.parent_calc_folder = donor.outputs.remote_folder
            dm_source = f'reusing DM from CalcJob<{donor.pk}> {donor.uuid}'
        else:
            inputs.pop('parent_calc_folder', None)
            dm_source = 'starting a fresh SCF (no compatible DM available)'
        self.ctx.walltime_restarts += 1
        count = self.ctx.walltime_restarts
        inputs.metadata['call_link_label'] = f'iteration_{self.ctx.iteration:02d}_walltime_{count:02d}'
        child = self.submit(self.process_class, **inputs)
        self.report(f'Walltime restart {count} after CalcJob<{node.pk}> {node.uuid}: '
                    f'using checkpoint StructureData<{geometry.pk}> {geometry.uuid}, '
                    f'{dm_source}. Submitted CalcJob<{child.pk}>.')
        return ToContext(walltime_child=child)

    def inspect_process(self):
        node = self.ctx.children[-1]
        if node.is_excepted and self.inputs.on_unhandled_failure.value == 'pause':
            message = f'CalcJob<{node.pk}> {node.uuid} excepted. Inspect its report. Play to retry the same inputs.'
            self.report(message)
            self.pause(message)
            return None
        result = super().inspect_process()
        if self.ctx.iteration == 0:
            # Core resets the scientific iteration index on pause_on_max_iterations.
            # The next iteration must also start indexing a new list of children.
            self.ctx.children = []
        return result
