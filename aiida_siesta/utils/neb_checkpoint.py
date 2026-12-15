"""Verify a committed FLOS path against accepted SCFs, forces and NEB.results."""
import re

import numpy as np
from aiida import orm
from aiida.engine import calcfunction

from aiida_siesta.utils.structures import add_ghost_sites_to_structure


def snapshot(stream, count, atoms):
    tag, local, step, ci_after, images, relaxed = stream.readline().split()
    local, step, ci_after, images, relaxed = map(int, (local, step, ci_after, images, relaxed))
    if tag != 'FLOS-NEB-1' or images != count or not 1 <= local <= step or ci_after < 0 or relaxed not in (0, 1):
        raise ValueError('Invalid native NEB checkpoint header')
    energies = []
    coordinates = []
    for index in range(count):
        label, size, energy = stream.readline().split()
        if int(label) != index or int(size) != atoms:
            raise ValueError('Incomplete or misordered NEB checkpoint')
        energies.append(float(energy))
        coordinates.append([[float(x) for x in stream.readline().split()] for _ in range(atoms)])
    positions = np.asarray(coordinates)
    if (positions.shape != (count, atoms, 3) or stream.read().strip()
            or not np.isfinite(energies).all() or not np.isfinite(positions).all()):
        raise ValueError('Invalid NEB checkpoint energies or positions')
    return local, step, ci_after, bool(relaxed), energies, positions


def profiles(stream, count, cycles):
    """Stop at the committed cycle. A later write can have been interrupted."""
    rows = []
    for line in stream:
        if line.strip() and not line.lstrip().startswith('#'):
            fields = line.split()
            if len(fields) != 6:
                raise ValueError('Incomplete NEB.results record before the checkpoint')
            row = [float(x) for x in fields]
            if not np.isfinite(row).all() or row[0] != len(rows) % count or row[-1] < 0:
                raise ValueError('Invalid NEB.results image order, energy or force')
            rows.append(row)
            if len(rows) == count * cycles:
                return np.array(rows).reshape(cycles, count, 6)
    raise ValueError('NEB.results ends before the committed checkpoint')


def verify_stdout(stream, records):
    """Pair full precision Lua energies with SIESTA's explicit SCF success messages."""
    count = records.shape[1]
    expected = iter([0, count - 1, *range(1, count - 1)])
    evaluated = {}
    forces = []
    climbing = []
    active = []
    cycle = 0
    scf_ok = False
    complete = False
    for line in stream:
        line = line.strip()
        if 'SCF_NOT_CONV' in line and 'wall time exhaustion' not in line:
            raise ValueError('Genuine SCF failure in the SIESTA output')
        if line == 'LUA/NEB complete':
            complete = cycle == len(records)
        if cycle == len(records):
            continue
        if line.startswith('SCF cycle converged after '):
            scf_ok = True
        elif line.startswith('LUA/NEB evaluated image '):
            fields = line.split()
            if len(fields) != 6 or fields[-2] != 'energy':
                raise ValueError('Invalid Lua energy record')
            index = int(fields[3])
            if index != next(expected, None) or not scf_ok:
                raise ValueError('Missing converged SCF or misordered evaluated image')
            evaluated[index] = float(fields[-1])
            scf_ok = False
        elif line.startswith('NEB: max F on image '):
            match = re.fullmatch(r'NEB: max F on image (\d+) =\s*(\S+), climbing = (true|false)', line)
            if not match or int(match[1]) != len(forces) + 1 or next(expected, None) is not None:
                raise ValueError('Incomplete native NEB force report')
            forces.append(float(match[2]))
            if match[3] == 'true':
                active.append(int(match[1]))
            if len(forces) == count - 2:
                if not np.allclose([evaluated[i] for i in range(count)], records[cycle, :, 2],
                                   atol=1e-8, rtol=6e-14):
                    raise ValueError('Replica SCF energies disagree with NEB.results')
                if not np.allclose(forces, records[cycle, 1:-1, 5], atol=5.01e-6, rtol=0):
                    raise ValueError('Native NEB forces disagree with NEB.results')
                climbing.append(active)
                active = []
                cycle += 1
                expected = iter(range(1, count - 1))
                forces = []
    if cycle != len(records):
        raise ValueError('Missing verified SCFs or force reports for the checkpoint')
    return complete, climbing


def barrier_history(records, step, ci_after, previous, threshold, climbing=None):
    """Range of each directional barrier over three consecutive post-warmup profiles."""
    energies = records[:, :, 2]
    barriers = energies.max(axis=1)[:, None] - energies[:, [0, -1]]
    start = step - len(records) + 1
    window = list(previous.get('window_ev', []))
    if previous:
        if start != previous['step']:
            raise ValueError('The continuation does not start at the previous checkpoint')
        # A fresh SCF at the repeated geometry can select a different electronic solution.
        if not np.allclose(energies[0], previous['energies_ev'], atol=1e-5, rtol=0):
            window = []
    for i, pair in enumerate(barriers.tolist()):
        if climbing is not None and not climbing[i]:
            window = []
            continue
        if i == 0 and previous:
            continue
        window = (window + [pair])[-3:] if start + i > ci_after else []
    ranges = np.ptp(window, axis=0).tolist() if len(window) == 3 else []
    return dict(first_step=start, step=step, window_ev=window, ranges_ev=ranges,
                barrier_stable=bool(ranges and threshold is not None and max(ranges) <= threshold),
                barriers_ev=barriers.tolist(), energies_ev=energies[-1].tolist())


@calcfunction
def assess_segment(retrieved, starting_path, output_filename, previous=None, threshold_ev=None, basis=None,
                   climbing_after=None):
    """The trajectory and decision both link to the immutable retrieved calculation output."""
    from aiida.orm.nodes.data.structure import Kind

    repo = retrieved.base.repository
    initial = starting_path.get_array('positions')
    count, atoms, _ = initial.shape
    kinds = [Kind(raw=k) for k in starting_path.base.attributes.get('kinds')]
    template = starting_path.get_step_structure(0, custom_kinds=kinds)
    full, _ = add_ghost_sites_to_structure(template, basis)
    threshold = threshold_ev.value if threshold_ev is not None else None
    try:
        if 'NEB.checkpoint' not in repo.list_object_names():
            raise ValueError('No complete FLOS checkpoint was retrieved')
        with repo.open('NEB.checkpoint') as handle:
            local, step, ci_after, relaxed, energy, positions = snapshot(handle, count, len(full.sites))
        if previous is None and local != step:
            raise ValueError('Unexpected counter in initial segment')
        if climbing_after is not None and ci_after != climbing_after.value:
            raise ValueError('The driver did not use the requested climbing-image delay')
        if previous is not None and ci_after != previous['ci_after']:
            raise ValueError('The climbing-image delay changed at restart')
        if not np.allclose(positions[[0, -1], :atoms], initial[[0, -1]], atol=1e-7, rtol=0):
            raise ValueError('Checkpoint endpoints differ from the input path')
        if len(full.sites) > atoms and not np.allclose(positions[:, atoms:],
                [s.position for s in full.sites[atoms:]], atol=1e-7, rtol=0):
            raise ValueError('Checkpoint ghost sites differ from the fixed basis positions')
        with repo.open('NEB.results') as handle:
            rows = profiles(handle, count, local)
        if not np.allclose(rows[-1, :, 2], energy, rtol=6e-14, atol=1e-8):
            raise ValueError('Snapshot and last committed energies disagree')
        if 'MESSAGES' in repo.list_object_names():
            with repo.open('MESSAGES') as handle:
                if any('SCF_NOT_CONV' in line and 'wall time exhaustion' not in line for line in handle):
                    raise ValueError('SIESTA reported an unconverged electronic calculation')
        with repo.open(output_filename.value) as handle:
            finished, climbing = verify_stdout(handle, rows)
        # Older drivers logged candidate maxima even during warm-up.
        for i in range(local):
            if step - local + i + 1 <= ci_after:
                climbing[i] = []
        report = barrier_history(rows, step, ci_after, previous.get_dict() if previous is not None else {}, threshold,
                                 climbing if climbing_after is not None else None)
    except (OSError, KeyError, ValueError, IndexError) as exc:
        return {'status': orm.Dict(dict(usable=False, reason=str(exc)))}

    frames = []
    for xyz in positions:
        frame = template.clone()
        frame.reset_sites_positions(xyz[:atoms].tolist())
        frames.append(frame)
    path = orm.TrajectoryData(structurelist=frames)
    path.base.attributes.set_many(dict(kinds=[k.get_raw() for k in kinds], neb_iterations=step,
                                      barrier=float(np.ptp(energy))))
    for column, key in enumerate(('reaction_coordinates', 'energies', 'ediff', 'curvature', 'max_force'), 1):
        path.set_array(key, rows[-1, :, column])
    converged = relaxed and finished
    if climbing_after is not None and converged and not climbing[-1]:
        # Preserve the path for inspection. The recovery workflow pauses if a
        # completed calculation did not confirm the requested convergence.
        converged = False
        report['reason'] = ('Forces converged during ordinary NEB before climbing was enabled' if step <= ci_after else
                            'Forces converged but FLOS found no climbing image. Inspect the sampled energy profile')
    report.update(usable=True, native_converged=converged, threshold_ev=threshold, ci_after=ci_after,
                  climbing_images=climbing[-1],
                  max_force_ev_ang=float(rows[-1, 1:-1, 5].max()))
    return {'path': path, 'status': orm.Dict(report)}
