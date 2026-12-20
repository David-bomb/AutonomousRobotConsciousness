"""H-23/29/30. Positive list for the final comparison of named files. Hash the entire unopened ZIP externally too."""
from scope112 import *
import collections,zipfile
import safeseal112 as base
from unittest.mock import patch
HERE=Path(__file__)
OUT=X/'checks/core-seal'/digest(HERE)[:10]
MIX={**base.MIX,'results/E-0103/through-leader-family-verification.json':'verify_series.py'}
CORE={'receipt.json','config.json','registration.json','plan.json','binding.json','train-result.json'}
def kind(k):
    p=Path(k);q=D/k
    require(not p.is_absolute() and name(q)==k and '..' not in p.parts and permitted(q),'invalid entry')
    if k in MIX:return 'mixed'
    if p.name.endswith(('.pt','.pt.gz','.pth','.safetensors','.ckpt')):return 'policy_or_state'
    if p.suffix in ('.py','.h','.cpp','.cu','.c','.pyd'):return 'source'
    if p.name in ('train.jsonl','groups.jsonl','parent-groups.jsonl'):return 'training_tape'
    if k=='results/E-0018/data/dev.jsonl':return 'dev'
    if any(any(v in s.casefold()for v in ('holdout','heldout','validation','service-hard','service-safe'))for s in p.parts):return 'report'
    if p.suffix in ('.npy','.npz','.bin'):return 'array'
    if p.name=='COMMIT' or p.name in CORE:return 'control'
    # A matching ZIP digest covers omitted reports, but not their working originals.
    return 'report'
def plan():
    require(digest(Path(base.__file__))=='9a93d5443807785d28d3bd0165ac61865a61157a3ae2e8794824fc81db715684','reference')
    proof,allowed,blocked,seal=ORIG()
    require(len([k for k in allowed if kind(k)=='policy_or_state'])==13616,'state coverage')
    require(not any(k.endswith('-verification.json') or k in MIX for k in allowed),'extra evaluation')
    require(all(v['sha256']not in blocked for k,v in allowed.items()),'same bytes')
    return proof,allowed,blocked,seal
ORIG=base.plan
def save_checked(p,x):
    if p==OUT/'scope.json':
        x=dict(x,implementation=digest(Path(base.__file__)),known_mixed=sorted(MIX),scope=
              'Whole archive SHA-256 and component comparison restricted to explicitly listed types. Three known mixed reports excluded. Other exclusions are conservative and do not imply external contents.')
    return save(p,x)
def main(cmd):
    require(cmd in ('plan','final'),'mode')
    with patch.multiple(base,MIX=MIX,HERE=HERE,OUT=OUT,group=kind,plan=plan,save=save_checked):
        if cmd=='plan':plan()
        else:
            require((OUT/'scope.json').exists(),'precheck before final seal')
            base.verify()
if __name__=='__main__':main(sys.argv[1])
