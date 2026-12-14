"""Submission-local protocol registries must not leak between app instances."""

from copy import deepcopy

import pytest

from aiida_siesta.utils.protocols_system.protocols import ProtocolManager


def registry(cutoff):
    return {
        'submitted': {
            'description': 'submission-local test protocol',
            'parameters': {'mesh-cutoff': cutoff},
            'basis': {},
            'kpoints': {'distance': 0.1},
            'pseudo_family': 'submission-pseudos',
        }
    }


def test_submission_registries_are_independent(monkeypatch):
    from aiida_pseudo.groups.family.pseudo import PseudoPotentialFamily

    PseudoPotentialFamily.collection.get_or_create(label='submission-pseudos')
    monkeypatch.setenv('AIIDA_SIESTA_PROTOCOLS', '/unrelated/missing-file.yaml')
    original = registry('200 Ry')
    before = deepcopy(original)
    first = ProtocolManager(protocols=original, default_protocol='submitted')
    second = ProtocolManager(protocols=registry('300 Ry'), default_protocol='submitted')
    original['submitted']['parameters']['mesh-cutoff'] = '999 Ry'
    assert first.get_protocol('submitted') == before['submitted']
    assert second.get_protocol('submitted')['parameters']['mesh-cutoff'] == '300 Ry'


def test_explicit_registry_retains_validation():
    invalid = registry('200 Ry')
    invalid['submitted']['pseudo_family'] = 'not-installed'
    with pytest.raises(RuntimeError, match='pseudo_family'):
        ProtocolManager(protocols=invalid, default_protocol='submitted')
