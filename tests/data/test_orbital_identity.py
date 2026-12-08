"""The sisl API adapter preserves the quantum labels and sampled radial basis."""

import numpy as np
import sisl


def test_orbital_identity_and_private_temporary_files(generate_ion_data, tmp_path, monkeypatch):
    ion = generate_ion_data('Si')
    reference_path = tmp_path / 'reference.ion.xml'
    reference_path.write_text(ion.get_content())
    reference = sisl.get_sile(reference_path).read_basis()
    sentinel = tmp_path / 'tmp.ion.xml'
    sentinel.write_text('unrelated user file')
    monkeypatch.chdir(tmp_path)
    converted = ion.get_orbitals()
    assert sentinel.read_text() == 'unrelated user file'
    assert len(converted) == len(reference.orbitals)
    for actual, original in zip(converted, reference.orbitals, strict=True):
        for key in ('n', 'l', 'm', 'P', 'R', 'q0'):
            assert actual.attributes[key] == getattr(original, key)
        zeta = original.zeta if hasattr(original, 'zeta') else original.Z
        assert actual.attributes['Z'] == zeta
        assert actual.name() == original.name()
        for key in ('r', 'f'):
            np.testing.assert_array_equal(actual.orb.__getstate__()[key], original.orb.__getstate__()[key])
