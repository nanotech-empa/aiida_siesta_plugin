"""Recover native SIESTA NEB paths on confirmed walltime interruptions."""
from math import isfinite

from aiida import orm
from aiida.engine import while_

from aiida_siesta.calculations.siesta import SiestaCalculation
from aiida_siesta.utils.neb_checkpoint import assess_segment
from aiida_siesta.workflows.neb_base import SiestaBaseNEBWorkChain
from aiida_siesta.workflows.recovery import nonnegative


def positive_threshold(value, _):
    if not isfinite(value.value) or value.value <= 0:
        return 'The barrier threshold must be positive and finite (eV).'
    return None


def validate_climbing_after(value, _):
    if value.value < 0:
        return 'The number of ordinary NEB iterations must be nonnegative.'
    return None


class SiestaNEBRecoveryWorkChain(SiestaBaseNEBWorkChain):
    """Use atomic path snapshots from the bundled FLOS driver."""
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input('max_walltime_restarts', valid_type=orm.Int, default=lambda: orm.Int(5), validator=nonnegative)
        spec.input('barrier_threshold_ev', valid_type=orm.Float, required=False, validator=positive_threshold)
        spec.input('climbing_after', valid_type=orm.Int, required=False, validator=validate_climbing_after,
                   help='Ordinary NEB iterations before requiring climbing. Zero enables it immediately. '
                        'Omit for legacy drivers with their own convergence policy.')
        spec.output('barrier_status', valid_type=orm.Dict, required=False)
        spec.output_namespace('segments', dynamic=True, valid_type=orm.Dict, required=False)
        spec.exit_code(203, 'ERROR_NO_VERIFIED_PATH', message='No verified NEB path at the last interruption.')
        spec.outline(cls.create_reference_structure, cls.initialize,
                     while_(cls.needs_attempt)(cls.run_neb, cls.inspect_segment), cls.finish)

    def initialize(self):
        self.ctx.repeat = True
        self.ctx.attempt = 0
        self.ctx.walltime_restarts = 0

    def needs_attempt(self):
        return self.ctx.repeat

    def configure_segment(self, inputs):
        self.ctx.attempt += 1
        inputs['metadata']['call_link_label'] = f'neb_attempt_{self.ctx.attempt:03d}'
        inputs['metadata']['options']['walltime_recovery'] = True
        previous = self.ctx.get('decision')
        offset = previous['step'] - 1 if previous is not None else 0
        parameters = inputs['lua']['parameters'].get_dict()
        parameters['neb_iteration_offset'] = offset
        if 'climbing_after' in self.inputs:
            parameters['neb_climbing_after'] = self.inputs.climbing_after.value
        inputs['lua']['parameters'] = orm.Dict(parameters)
        inputs['lua']['retrieve_list'] = orm.List([*inputs['lua']['retrieve_list'].get_list(), 'NEB.checkpoint'])

    def inspect_segment(self):
        job = self.ctx.neb_wk
        codes = SiestaCalculation.exit_codes
        timeout = job.is_failed and job.exit_status in (
            codes.ERROR_SCHEDULER_OUT_OF_WALLTIME.status, codes.SIESTA_OUT_OF_TIME.status)
        if not (timeout or job.is_finished_ok):
            message = (f'CalcJob<{job.pk}>: {job.exit_message or job.process_state.value}. Inspect the report. '
                       'Play explicitly to retry the same input path.')
            self.report(message)
            self.pause(message)
            return
        if 'retrieved' not in job.outputs:
            self.pause_incomplete(job, 'No retrieved SIESTA output')
            return
        kwargs = {}
        if 'basis' in self.inputs:
            kwargs['basis'] = self.inputs.basis
        if 'barrier_threshold_ev' in self.inputs:
            kwargs['threshold_ev'] = self.inputs.barrier_threshold_ev
        if 'climbing_after' in self.inputs:
            kwargs['climbing_after'] = self.inputs.climbing_after
        if 'decision' in self.ctx:
            kwargs['previous'] = self.ctx.decision
        result = assess_segment(job.outputs.retrieved, self.ctx.get('restart_path', self.inputs.starting_path),
                                orm.Str(job.get_option('output_filename')), **kwargs)
        decision = result['status']
        self.ctx.last_assessment = decision
        self.out(f'segments.attempt_{self.ctx.attempt:03d}', decision)
        if not decision['usable'] or (job.is_finished_ok and not decision['native_converged']):
            reason = decision.get_dict().get('reason', 'native force convergence was not confirmed')
            self.pause_incomplete(job, reason)
            return
        self.ctx.decision = decision
        self.ctx.restart_path = result['path']
        if decision['native_converged'] or (timeout and decision['barrier_stable']):
            self.ctx.repeat = False
            return
        self.report(f'Walltime at CalcJob<{job.pk}>. Verified iteration {decision["step"]}, '
                    f'TrajectoryData<{result["path"].pk}>. Continuing with fresh replica SCFs and optimizer state.')
        if self.ctx.walltime_restarts >= self.inputs.max_walltime_restarts.value:
            message = (f'Walltime retry limit ({self.inputs.max_walltime_restarts.value}) reached. '
                       f'Play for one additional attempt from TrajectoryData<{result["path"].pk}>.')
            self.report(message)
            self.pause(message)
        self.ctx.walltime_restarts += 1

    def pause_incomplete(self, job, reason):
        self.ctx.repeat = False
        self.ctx.invalid = True
        message = (f'CalcJob<{job.pk}>: {reason.rstrip(".")}. Inspect outputs; '
                   'playing will end without resubmitting.')
        self.report(message)
        self.pause(message)

    def finish(self):
        if 'last_assessment' in self.ctx:
            self.out('barrier_status', self.ctx.last_assessment)
        if 'restart_path' in self.ctx:
            self.out('neb_output_package', self.ctx.restart_path)
        if self.ctx.get('invalid'):
            return self.exit_codes.ERROR_NO_VERIFIED_PATH
