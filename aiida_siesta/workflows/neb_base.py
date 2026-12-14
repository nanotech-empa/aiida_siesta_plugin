# -*- coding: utf-8 -*-
"""
Base workchain for NEB calculations.
"""
from aiida import orm
from aiida.common.folders import SandboxFolder
from aiida.engine import ToContext, WorkChain, calcfunction
from aiida.orm.nodes.data.structure import Kind

from aiida_siesta.calculations.siesta import SiestaCalculation
from aiida_siesta.utils.structures import add_ghost_sites_to_structure
from aiida_siesta.utils.xyz_utils import write_xyz_file_from_structure

# pylint: disable=protected-access


@calcfunction
def prepare_neb_images(path, basis=None):
    """Stage the replica files with an input link to the exact trajectory used."""
    kinds = [Kind(raw=k) for k in path.base.attributes.get('kinds')]
    with SandboxFolder() as folder:
        for i in range(path.numsteps):
            image = path.get_step_structure(i, custom_kinds=kinds)
            structure, _ = add_ghost_sites_to_structure(image, basis)
            write_xyz_file_from_structure(structure, folder.get_abs_path(f'image-{i}.xyz'))
        return orm.FolderData(tree=folder.abspath)


@calcfunction
def parse_neb(retrieved, ref_structure, expected_images=None):
    """
    Wrapper to preserve provenance.

    :param: retrieved:  the retrieved folder from a NEB calculation
                        (containing .xyz files and NEB data files)
    :param: ref_structure: a reference structure
    :return: a Trajectory object generated from the .xyz files, and
             with extra arrays for NEB results.
    """
    from tempfile import TemporaryDirectory
    from pathlib import Path

    import numpy as np

    from aiida_siesta.utils.neb import parse_neb_results
    from aiida_siesta.utils.xyz_utils import get_positions_from_xyz_file

    with TemporaryDirectory() as directory:
        retrieved.base.repository.copy_tree(directory)
        folder = Path(directory)
        images = {p.name for p in folder.glob('image-*.xyz')}
        count = len(images) if expected_images is None else expected_images.value
        if count < 3 or images != {f'image-{i}.xyz' for i in range(count)}:
            return None
        if not (folder / 'NEB.results').is_file():
            return None
        structures = []
        try:
            for index in range(count):
                positions = get_positions_from_xyz_file(folder / f'image-{index}.xyz')
                if not np.isfinite(positions).all():
                    return None
                image = ref_structure.clone()
                # Ghost sites follow the physical atoms.
                image.reset_sites_positions(positions[:len(image.sites)])
                structures.append(image)
            result = parse_neb_results(folder / 'NEB.results', orm.TrajectoryData(structurelist=structures))
        except (ValueError, TypeError):
            return None
    result.base.attributes.set('kinds', [kind.get_raw() for kind in ref_structure.kinds])
    return result


def validate_starting_path(value, _):
    """
    Validate starting_path input port.
    """
    if value.numsteps == 0:
        return 'The trajectory data object does not contain any structures'

    if value.numsteps == 1:
        return 'The trajectory data object does not represent a path'

    if value.numsteps == 2:
        return 'The trajectory data object contains only two structures...'

    if "kinds" not in value.base.attributes.all:
        return "No kinds attribute found in TrajectoryData object"


class SiestaBaseNEBWorkChain(WorkChain):
    """
    Workchain to run a NEB MEP optimization starting from a guessed path.

    In theory, such task can be accomplished using directly the SiestaCalculation
    and passing the guessed path as xyz files in lua.input_files input (see
    `examples/plugins/siesta/example_neb.py`). Here, instead, the
    guessed path must be specified as a set of structures in a `TrajectoryData` object.
    The structures in `TrajectoryData` are then transformed in xyz files and placed
    in a directory that is the passed to lua.input_files when the SiestaCalculation is called.
    This better preserves the provenance. Moreover allows cleaner use of ghost (often necessaries)
    Finally, we have a dedicated output containing all the NEB quantities.
    This workchain can also become the place where to deal with possible errors due
    to the lua features.
    """

    @classmethod
    def define(cls, spec):
        """
        Define the specs.
        """
        super().define(spec)

        #Nothe that the structure is not required, all comes from the `starting_path`
        spec.expose_inputs(SiestaCalculation, exclude=('structure', 'lua', 'metadata'))

        # We might enforce the kinds annotation by using a new data type,
        # but it would be wasteful
        spec.input(
            'starting_path', valid_type=orm.TrajectoryData, help='Starting Path', validator=validate_starting_path
        )
        spec.input('neb_script', valid_type=orm.SinglefileData, help='Lua script for NEB engine')

        spec.input('options', valid_type=orm.Dict, help='Options')

        # These, together with n_images, are passed as 'lua' parameters
        spec.input('spring_constant', valid_type=orm.Float, default=lambda: orm.Float(0.1))
        # spec.input('climbing_image', valid_type=orm.Bool, required=False)
        # spec.input('max_number_of_neb_iterations', valid_type=orm.Int, required=False)

        spec.output('neb_output_package', valid_type=orm.TrajectoryData)

        spec.outline(
            cls.create_reference_structure,
            cls.run_neb,
            cls.run_results,
        )
        spec.exit_code(201, 'ERROR_NEB_CALC', message='The NEB calculation failed')
        spec.exit_code(202, 'NO_NEB_XYZ_FILES', message='The .xyz files or the NEB.results file could not be retrieved')

    def create_reference_structure(self):
        """
        Create the reference structure with custom kinds.
        """
        path = self.inputs.starting_path

        # Create proper kinds list from list of raw dictionaries
        _kinds_raw = path.base.attributes.get('kinds')
        _kinds = [Kind(raw=kr) for kr in _kinds_raw]

        ref_structure = path.get_step_structure(0, custom_kinds=_kinds)
        self.ctx.reference_structure = ref_structure

    def run_neb(self):
        """
        Run a SiestaCalculation with a specific NEB images input.
        """
        inputs = self.exposed_inputs(SiestaCalculation)

        neb_path = self.ctx.get('restart_path', self.inputs.starting_path)

        lua_input_files = prepare_neb_images(neb_path, **(
            {'basis': self.inputs.basis} if 'basis' in self.inputs else {}))

        n_images = self.inputs.starting_path.numsteps - 2

        spring_constant = self.inputs.spring_constant.value

        lua_parameters = {}
        lua_parameters['neb_spring_constant'] = spring_constant
        lua_parameters['number_of_internal_images_in_path'] = n_images
        lua_parameters['neb_image_file_prefix'] = 'image-'

        inputs['lua'] = {}
        inputs['lua']['script'] = self.inputs.neb_script
        inputs['lua']['input_files'] = lua_input_files
        inputs['lua']['parameters'] = orm.Dict(dict=lua_parameters)
        inputs['lua']['retrieve_list'] = orm.List(list=['*.xyz', 'NEB.results'])

        inputs['structure'] = self.ctx.reference_structure

        # We follow interface of SiestaBaseWorkChain where resources are in the options
        # input, then we pass it to the calculation as metadata.
        inputs['metadata'] = {
            "label": "NEB calculation",
            'options': self.inputs.options.get_dict(),
        }

        self.configure_segment(inputs)
        running = self.submit(SiestaCalculation, **inputs)
        self.report(f'Launched SiestaCalculation<{running.pk}> for NEB.')

        return ToContext(neb_wk=running)

    def configure_segment(self, inputs):
        """Hook for the checkpoint-aware native driver."""

    def run_results(self):
        """
        Get the results.
        """
        if not self.ctx.neb_wk.is_finished_ok:
            return self.exit_codes.ERROR_NEB_CALC

        self.report('NEB calculation concluded succesfully.')

        outps = self.ctx.neb_wk.outputs

        # Use the 'retrieved' folder and parse the NEB data here
        retrieved_folder = outps['retrieved']
        ref_structure = self.ctx.reference_structure

        annotated_traj = parse_neb(retrieved_folder, ref_structure, orm.Int(self.inputs.starting_path.numsteps))
        # Get better diagnostics from calcfunction...
        if not isinstance(annotated_traj, orm.TrajectoryData):
            return self.exit_codes.NO_NEB_XYZ_FILES
        if annotated_traj.numsteps == 0:
            return self.exit_codes.NO_NEB_XYZ_FILES

        self.report('NEB outputs retrived succesfully.')

        self.out('neb_output_package', annotated_traj)
        n_iterations = annotated_traj.base.attributes.get('neb_iterations')
        self.report(f'NEB process done in {n_iterations} iterations.')


#    @classmethod
#    def inputs_generator(cls):  # pylint: disable=no-self-argument,no-self-use
#        from aiida_siesta.utils.inputs_generators import BaseWorkChainInputsGenerator
#        return BaseWorkChainInputsGenerator(cls)
