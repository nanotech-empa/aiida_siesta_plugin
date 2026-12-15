"""An optimizer choice is part of the script, including on resubmission."""

from io import BytesIO

import pytest
from aiida import orm

from aiida_siesta.utils.neb_driver import neb_script, script_optimizer


@pytest.mark.parametrize('name', ['cg', 'fire', 'lbfgs'])
def test_script_records_optimizer(aiida_profile, name):
    driver = neb_script(name).store()
    reloaded = orm.load_node(driver.uuid)
    assert reloaded.filename == 'neb.lua'
    assert script_optimizer(reloaded) == name
    assert reloaded.get_content().splitlines()[0] == f'local neb_optimizer = "{name}"'
    assert b'LUA/NEB optimizer' in reloaded.get_content(mode='rb')


def test_driver_default_and_invalid_optimizer(aiida_profile):
    assert script_optimizer(neb_script()) == 'cg'
    assert script_optimizer(orm.SinglefileData(file=BytesIO(b'-- custom driver'))) is None
    with pytest.raises(ValueError, match='Unknown NEB optimizer'):
        neb_script('bogus')
