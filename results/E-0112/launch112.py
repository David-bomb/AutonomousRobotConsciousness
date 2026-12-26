"""H-22. Use explicit module names for paired startup. Preserve the seed implementation and its signed tests."""
from pathlib import Path
import sys
import drive_sources112 as source_driver
import drive_outlets112 as outlet_driver
import seedtrack112 as seed_control
import stream112 as stream
import bridge112 as bridge
from scope112 import X,require,digest,save,name
from unittest.mock import patch
ENTRY=Path(__file__)
CHECK=X/'checks/import-bindings'/digest(ENTRY)[:10]
def check():
    require(seed_control.launch is source_driver.launch and not hasattr(seed_control.launch,'CODE'),'shadowing not reproduced')
    rejected=None
    try:seed_control.run('first','check')
    except AttributeError as ex:rejected=str(ex)
    require(rejected and 'CODE'in rejected,'negative')
    require(seed_control.BASE_INIT is stream.seed_policy,'seed implementation')
    for folder in (source_driver.FIRST,source_driver.SIB):
        source_driver.launch(folder,'check')
    require(outlet_driver.checked and outlet_driver.o and outlet_driver.F_CODE,'leaders')
    proof=seed_control.proof()
    f=CHECK/'verified.json'
    save(f,dict(rejected=rejected,scope='first and siblings driver, no dependency training attempted. Leaders bindings checked only.',
         proof=digest(proof),code={name(p):digest(p) for p in (ENTRY,seed_control.SELF,Path(source_driver.__file__),Path(outlet_driver.__file__))}))
    print(name(f),flush=True)
    return f
def main(k,who):
    fixture=check()
    if who=='check':return
    require(k in ('first','siblings','leaders')and who in ('A','B','run'),'mode')
    files=[ENTRY,fixture,seed_control.SELF,Path(seed_control.wire.__file__),seed_control.proof()]
    with patch.object(stream,'seed_policy',seed_control.seeded):
        if k in ('first','siblings'):
            source_driver.CODE.extend(files)
            folder=source_driver.FIRST if k=='first'else source_driver.SIB
            def wrapped(_path,root,args):return bridge.run_pair(ENTRY,root,args)
            with patch.object(source_driver,'run_pair',wrapped):source_driver.launch(folder,who)
        else:
            outlet_driver.F_CODE.extend([Path(outlet_driver.__file__),*files])
            outlet_driver.checked(k)
            with patch.object(outlet_driver.o,'transfer_input',outlet_driver.local_rx):
                if who=='run':
                    outlet_driver.prep_reg(k)
                    bridge.run_pair(ENTRY,outlet_driver.FEED/k,[k])
                else:outlet_driver.work_outlet(k,who)
if __name__=='__main__':main(*sys.argv[1:])
