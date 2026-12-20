"""Positive list for explicitly registered controls with selected archival banks.
The primary worker classifier remains unchanged. Never allows historical weights.
"""
from scope112 import *
import access112 as core
from unittest.mock import patch
DEST=X/'checks/control-inputs'/digest(Path(__file__))[:10]
OLD=X/'historical-experience'
TABLE={'cross/W0':['native'],'cross/A00':['native','goal'],'cross/A01':['native'],'cross/A10':['goal'],
       'nominal-effect/offline/A0P':['native'],'nominal-effect/offline/AP0':['goal']}
def run(path):
    kinds=TABLE[path];where=X/path
    parent=read(OLD/'verified.json')
    require(parent['registration']==digest(OLD/'registration.json'),'bank identity')
    spec=read(where/'registration.json')['spec']
    require(spec['primary']==False and spec['label']==where.name and set(kinds)=={n for n,b in spec['banks'].items()if b['original_check']},'control')
    ok={name(OLD/n):digest(OLD/n)for n in ('registration.json','verified.json')}
    for key in kinds:
        bank=OLD/key;p=bank/'bank.json'
        require(parent[key]==spec['banks'][key]and parent[key]['file']==digest(p),'bound bank')
        ok[name(p)]=digest(p)
        for i,v in enumerate(read(p)['shards']):
            p=bank/f'{i:03}.npz'
            require(v['file']==digest(p)and p.resolve()==p,'shard')
            ok[name(p)]=v['file']
    base=core.classify
    def classify(v,arm):
        if v in ok:return 'fixed data'
        return base(v,arm)
    for probe in (name(OLD/'selected.z'),name(OLD/'weights.pt'),name(X/'archive-v1/before.zip'),name(X/'cross/W0/B/probe.bin')):
        try:classify(probe,'A')
        except ValueError:pass
        else:raise ValueError('unspecified file')
    with patch.object(core,'WHERE',DEST),patch.object(core,'classify',classify):
        result=core.assess(path,False)
    for arm in 'AB':
        seen=set(read(where/arm/'read-set.json'))
        require(ok.keys()<=seen and {v for v in seen if '/historical-experience/'in v}==ok.keys(),'observed old material')
    save(DEST/path/'verified.json',dict(inputs=ok,report=result,classifier=digest(Path(core.__file__)),scope='diagnostic historical data only',code=digest(Path(__file__))))
    print(name(DEST),path,len(ok),result['unique_A'])
if __name__=='__main__':
    for x in sys.argv[1:]:run(x)
