"""M-24. Only a declared AP0 evaluation inherits historical targets through an upstream job.
Endpoint assertions and permission for a direct archival read are deliberately separate.
"""
from scope112 import *
import readproof112 as rules,lineage112 as trace
from unittest.mock import patch
from contextlib import contextmanager
HERE=Path(__file__)
OUT=X/'checks/goal-readproof'/digest(HERE)[:10]
DIRECT=frozenset(trace.CONTROL_NAMES)
INDIRECT='nominal-effect/online/AP0'
def direct_gate(original):
    def checked(*a,**k):
        with patch.object(trace,'CONTROL_NAMES',DIRECT):
            return original(*a,**k)
    return checked
@contextmanager
def separate():
    require('nominal-effect/offline/AP0' in DIRECT and INDIRECT not in DIRECT,'baseline change')
    with patch.object(trace,'inspect',direct_gate(trace.inspect)),patch.object(trace,'CONTROL_NAMES',DIRECT|{INDIRECT}):
        yield
def fixture(at,linked,correct):
    k='nominal-effect/online/'+at;src='nominal-effect/offline/'+at
    def inspect(node,partial=False):
        require(node in (k,src) and k not in trace.CONTROL_NAMES and not partial,'direct read rule changed')
        return dict(refusal=False,archive_inputs=['goal']if linked and node==src else [],
            peers={src:['material']}if node==k else {},observations=[],external=[])
    def discard(p,v):return sha(pack(v))
    with patch.object(trace,'inspect',inspect),patch.object(trace,'save',discard):
        try:
            if correct:
                with separate():trace.collect([k])
            else:trace.collect([k])
        except ValueError as e:
            require(str(e)=='unexpected empirical control ancestry '+k,'wrong refusal')
            return 'reject'
    return 'accept'
def verify():
    table={}
    for at in ('AP0','AP1','APP','A0P'):
        for old in (False,True):
            b,a=[fixture(at,old,q)for q in (False,True)]
            expect='accept'if old==(at in ('AP0','A0P'))else'reject'
            require(a==expect and ((at=='AP0')==(a!=b)),'fixture')
            table[at+'-'+str(old)]=[b,a]
    return table
def main(argv):
    cases=verify()
    cfg=dict(implementation={name(p):digest(p) for p in (HERE,Path(rules.__file__),Path(trace.__file__))},
      injection=cases,only_additional_expected_inherited=INDIRECT,direct=sorted(DIRECT))
    save(OUT/'cases.json',cfg)
    with patch.object(rules,'WHERE',OUT),patch.object(rules,'HERE',HERE),separate():
        rules.main(argv)
    require(frozenset(trace.CONTROL_NAMES)==DIRECT,'unscoped mutation')
    if argv==['check']:
        require(len(read(OUT/'controls.json')['tests']['checks'])==62,'negative controls')
        save(OUT/'verified.json',dict(cases=digest(OUT/'cases.json'),paths=digest(OUT/'controls.json')))
    print(name(OUT),cases,flush=True)
if __name__=='__main__':main(sys.argv[1:])
