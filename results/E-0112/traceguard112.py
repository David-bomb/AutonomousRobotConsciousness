"""M-56. Nest the optimizer-trace wrapper only through the transaction reader.
Fit and assessment entry points continue to belong to the registered caller.
"""
from scope112 import *
import cutlist112
import restorelinks112 as fix,sealedfreeze112 as sf,contextlib
from unittest.mock import patch
ENTRY=Path(__file__)
@contextlib.contextmanager
def install(events=None):
    s=fix.learn
    require(sf.s is s and sf.ORIG_OBTAIN is s.obtain is fix.READ,'unknown trace dispatcher')
    with fix.install(events):
        reader=s.obtain
        require(reader is not fix.READ and s.install is not fix.LOAD,'inactive state check')
        with patch.object(sf,'ORIG_OBTAIN',reader),sf.hooks():
            require(s.obtain is sf.load_with and sf.ORIG_OBTAIN is reader,'inactive trace check')
            yield
    require(sf.ORIG_OBTAIN is s.obtain is fix.READ and s.install is fix.LOAD,'leak')
