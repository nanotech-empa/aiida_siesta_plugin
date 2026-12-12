"""The sisl API adapter preserves the quantum labels and sampled radial basis."""

from pathlib import Path

import numpy as np
import pytest
import sisl

from aiida_siesta.data.ion import IonData


@pytest.mark.parametrize('fixture', [
    'fixtures/ions/Si.ion.xml',
    'fixtures/ions/SiDiff.ion.xml',
    'fixtures/ions/SiTris.ion.xml',
    'fixtures/ions/Si_with_conf.ion.xml',
    'parsers/fixtures/siesta/default/Si.ion.xml',
    'parsers/fixtures/siesta/default/SiDiff.ion.xml',
])
def test_orbital_identity_and_private_temporary_files(fixture, tmp_path, monkeypatch):
    reference_path = Path(__file__).resolve().parents[1] / fixture
    ion = IonData(reference_path)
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
