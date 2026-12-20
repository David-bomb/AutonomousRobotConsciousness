"""M-57. Read-only validation of all existing early capsules, including incomplete publications."""
from scope112 import *
import cutlist112
import guided112 as g,once112 as early
ENTRY=Path(__file__)
def inspect(path,request):
    d=path.parent
    require(path.name==g.owner.EARLY and request['folder']==name(d)and g.owner.present(path)and
           digest(path)==sha(pack(request)),'foreign early assignment')
    cap=d/'dev-capsule.json'
    require(g.owner.present(cap),'missing capsule')
    obj=read(cap)
    require(set(obj)=={'body','sha256'}and sha(pack(obj))==digest(cap),'capsule encoding')
    body=obj['body']
    require(set(body)=={'binding','rows','score'} and obj['sha256']==sha(pack(body))and body['binding']==digest(path),'capsule binding')
    score=early.metrics(body['rows'],request['weights'])
    require(body['score']==score and request['names']==sha(pack(sorted(r['name']for r in body['rows']))),'capsule score or panel')
    proof=dict(start=digest(path),capsule=digest(cap),score=sha(pack(score)),ledger=score['tape'])
    for file,h in (('score.json',proof['score']),('dev.json',proof['ledger']),('dev-published.json',sha(pack(proof)))):
        if g.owner.present(d/file):require(digest(d/file)==h,'existing file '+file)
    return proof
def all_prior(ctx,ready,owner,panel,reference,allow_synthetic=False):
    require(set(ready)<=ctx['targets'],'foreign assignment')
    prefix='synthetic-'if allow_synthetic else 'e18-dev-'
    require(len(panel)==100 and all(r['name'].startswith(prefix)for r in panel),'panel type')
    result={}
    for token,digest_ in sorted(ready.items()):
        p=D/token
        require(digest(p)==digest_,'changed claim')
        expected=early.key(p.parent,owner,reference(p),panel)
        require(g.owner.validate(p,ctx)==expected,'wrong early owner or weights')
        result[token]=inspect(p,expected)
    return result
