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
    original=checked.inputs;old=checked.PAIR
    def sources():
        return [*original(),HERE,entry,test,gate.BASE/'registration.json',Path(gate.__file__)]
    def children(path,root,a):
        require(path==checked.SELF and a[0]==target,'dispatch')
        bind=read(root/'registration.json')['source']
        for f in sources():require(bind[f.relative_to(X.parent.parent).as_posix()]==digest(f),'incomplete binding')
        return old(HERE,root,a)
    print('W/A',target,args,'capture',plan['approved'],flush=True)
    with contextlib.ExitStack()as hooks:
        hooks.enter_context(patch.object(checked,'PAIR',children))
        hooks.enter_context(patch.object(checked,'inputs',sources))
        hooks.enter_context(patch.object(checked,'PROGRAMS',checked.PROGRAMS|{'stagegoals'}))
        if plan['approved']:hooks.enter_context(patch.object(gate.fit.Fitting,'step_once',gate.step))
        checked.execute(target,args)
if __name__=='__main__':execute(sys.argv[1],sys.argv[2:])
