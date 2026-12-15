"""Build a self-contained FLOS driver shared by all attempts of a native NEB."""
from io import BytesIO
from pathlib import Path

from aiida import orm

OPTIMIZERS = ('cg', 'fire', 'lbfgs')


def _header(optimizer):
    return f'local neb_optimizer = "{optimizer}"\n'


def script_optimizer(script):
    """Read the recorded choice, leaving arbitrary user drivers unidentified."""
    with script.open(mode='r') as handle:
        line = handle.readline()
    return next((name for name in OPTIMIZERS if _header(name) == line), None)


def neb_script(optimizer='cg'):
    """Keep the optimizer selection in the immutable WorkChain script input."""
    if optimizer not in OPTIMIZERS:
        raise ValueError(f'Unknown NEB optimizer. Choose one of {OPTIMIZERS}.')
    driver = Path(__file__).parents[1] / 'examples/fixtures/lua_scripts/neb.lua'
    header = _header(optimizer).encode()
    return orm.SinglefileData(file=BytesIO(header + driver.read_bytes()), filename='neb.lua')
