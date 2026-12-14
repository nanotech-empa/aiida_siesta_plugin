"""Check the envelope of a SIESTA binary DM in place with standard Python.

The workflow sends this module to the calculation computer on stdin. Only
the header and row counts cross into memory. Matrix elements stay on disk.
"""
import os
import struct
import sys


def check_dm(handle):
    """Verify the size implied by all rows and spins, including the closing record."""
    size = os.fstat(handle.fileno()).st_size
    marker = handle.read(4)
    endian = next((e for e in ('<', '>') if marker in (struct.pack(e + 'i', 8), struct.pack(e + 'i', 20))), None)
    if endian is None:
        raise ValueError('unrecognised DM header')
    integer = struct.Struct(endian + 'i')
    header = handle.read(integer.unpack(marker)[0])
    rows, spins = struct.unpack_from(endian + 'ii', header)
    if handle.read(4) != marker or rows <= 0 or spins not in (1, 2, 4, 8) or rows * 12 > size:
        raise ValueError('invalid DM header or orbital count')
    row_marker = integer.pack(rows * 4)
    if handle.read(4) != row_marker:
        raise ValueError('invalid DM row-count record')
    counts = handle.read(rows * 4)
    if len(counts) != rows * 4 or handle.read(4) != row_marker:
        raise ValueError('incomplete DM row counts')
    nnz = 0
    for (count,) in integer.iter_unpack(counts):
        if count <= 0:
            raise ValueError('invalid DM sparsity')
        nnz += count
    # Column indices are int32 and each spin component has float64 values.
    expected = handle.tell() + 8 * rows * (1 + spins) + nnz * (4 + 8 * spins)
    if size != expected:
        raise ValueError('incomplete or unsupported DM record layout')
    handle.seek(-4, os.SEEK_END)
    if integer.unpack(handle.read(4))[0] != 8 * count:
        raise ValueError('incomplete final DM record')


if __name__ == '__main__':
    try:
        with open(sys.argv[1], 'rb') as stream:
            check_dm(stream)
    except FileNotFoundError:
        sys.exit(3)
    except (OSError, ValueError, struct.error) as error:
        sys.exit(str(error))
