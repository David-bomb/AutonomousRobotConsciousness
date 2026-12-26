"""Checked dispatch for the W/A factorial study. Both arms run through the same gate."""
import batchgate112 as gate,safeexec112 as checked
from scope112 import X,require,read,digest
from pathlib import Path
from unittest.mock import patch
import sys,contextlib
HERE=Path(__file__)
def execute(target,args):
    require(target in ('cross','shortgoals','thin','stagegoals'),'W/A only')
    test=checked.proof(gate.BASE)
    plan=read(test)
    require((plan['ratio']<=.95 or not plan['approved'])and len(plan['trials'])==2,'dense gate')
    for runs in plan['trials'].values():
        require(len(runs)==6 and [t['captured']for t in runs[2:]]==[False,True,True,False],'gate jobs')
        require(len({(v['log'],v['state'])for v in runs[2:]})==1,'different steps')
    entry=X/(target+'112.py')
    original=checked.inputs
    def sources():
        return [*original(),HERE,Path(checked.__file__),entry,test,gate.BASE/'registration.json',Path(gate.__file__)]
    print('W/A',target,args,'capture',plan['approved'],flush=True)
    with contextlib.ExitStack()as hooks:
        # The original run_pair function is the lookup key for all imported aliases.
        # Rebind only the subprocess entry point, recording both outer and inner runners.
        hooks.enter_context(patch.object(checked,'SELF',HERE))
        hooks.enter_context(patch.object(checked,'inputs',sources))
        hooks.enter_context(patch.object(checked,'PROGRAMS',checked.PROGRAMS|{'stagegoals'}))
        if plan['approved']:hooks.enter_context(patch.object(gate.fit.Fitting,'step_once',gate.step))
        checked.execute(target,args)
if __name__=='__main__':execute(sys.argv[1],sys.argv[2:])
