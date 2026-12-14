"""Read a SIESTA XV written by ioxv.F, preserving the input's AiiDA kinds."""

import numpy as np
from aiida.common.constants import elements
from ase.units import Bohr


def read_xv(handle, structure):
    """Require complete cell and atom records in input species/site order."""
    def vector(line):
        values = [float(field.replace('D', 'E')) for field in line.split()]
        if len(values) != 6 or not np.isfinite(values).all():
            raise ValueError('incomplete or non-finite XV coordinates or velocities')
        return values[:3]

    cell = np.array([vector(handle.readline()) for _ in range(3)]) * Bohr
    if abs(np.linalg.det(cell)) < 1.e-12:
        raise ValueError('singular XV cell')
    if int(handle.readline()) != len(structure.sites):
        raise ValueError('XV atom count differs from the input')
    atomic_numbers = {v['symbol']: k for k, v in elements.items()}
    species = {kind.name: (i, atomic_numbers[kind.symbol]) for i, kind in enumerate(structure.kinds, 1)}
    positions = []
    for site in structure.sites:
        fields = handle.readline().split()
        if len(fields) != 8 or tuple(map(int, fields[:2])) != species[site.kind_name]:
            raise ValueError('XV species or site order differs from the input')
        positions.append(vector(' '.join(fields[2:])))
    if any(line.strip() for line in handle):
        raise ValueError('extra records after the XV geometry')
    result = structure.clone()
    result.reset_cell(cell.tolist())
    result.reset_sites_positions((np.array(positions) * Bohr).tolist())
    return result


def out_of_time(folder, filenames):
    """Match SIESTA's explicit fatal diagnostic, even when XML is truncated."""
    entries = set(folder.list_object_names())
    for name in filenames:
        if name in entries:
            with folder.base.repository.open(name, mode='rb') as handle:
                # die() writes the diagnostic at termination. Avoid reading large SCF logs.
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - 65536))
                for line in handle.read().splitlines():
                    message = line.strip().removeprefix(b'FATAL:').strip()
                    if message in (b'OUT_OF_TIME: Time is up.', b'OUT_OF_TIME: Time is up at end of geometry step.'):
                        return True
    return False
