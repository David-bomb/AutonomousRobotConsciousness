"""H-35, M-50. Durable, destination-specific attribution before the evaluation marker.
The existing evaluator still owns all tensor, decision and publication logic.
"""
from scope112 import *
import cutlist112,claim112 as lock
import contextlib,stat
from unittest.mock import patch
ENTRY=Path(__file__)
OLD=lock.reserve
EARLY='dev-start.json'
LATE='evaluation-start.json'
EXISTING=['dev.json','score.json','dev-published.json','dev-capsule.json','evaluation-proof.json',
          'evaluation.bin','links.json','public.npz',EARLY,LATE,'verified.json','pairs.json']
def normalized(p):
    require(p.is_relative_to(X) and permitted(p),'unsafe root '+str(p))
    tail=p.relative_to(X).parts
    require(tail and all(q not in ('.','..')and q==q.rstrip(' .') and ':'not in q and
        not getattr(os.path,'isreserved',lambda s:False)(q)for q in tail),'unsafe suffix '+str(p))
    # Do not resolve a path through a nonexistent parent being created by the other claimant.
    existing=X
    for candidate in (X,*(X.joinpath(*tail[:j])for j in range(1,len(tail)+1))):
        try:info=candidate.lstat()
        except FileNotFoundError:
            require(candidate!=X,'missing project root')
            break
        attrs=getattr(info,'st_file_attributes',0)
        require(not stat.S_ISLNK(info.st_mode)and not attrs&stat.FILE_ATTRIBUTE_REPARSE_POINT and
                (candidate==p or stat.S_ISDIR(info.st_mode)),'unsafe component '+str(candidate)+' '+str(attrs))
        existing=candidate
    resolved=existing.resolve(strict=True)
    require(str(resolved)==str(existing),'alias '+str(existing)+' -> '+str(resolved))
def witness(p):
    normalized(p)
    require(p.name in (EARLY,LATE),'wrong marker')
    dest=p.parent.parent/'measurement-ownership'/(sha(name(p).encode('utf-8'))+'.json')
    normalized(dest)
    return dest
def present(p):
    normalized(p)
    if not p.exists():return False
    require(p.is_file(),'non-file at '+name(p))
    return True
def document(p,payload,ctx):
    return dict(authority=ctx['authority'],key=ctx['key'],guard=ctx['guard'],claims={name(p):sha(pack(payload))},
        request=payload,meaning='Reserved before evaluation. Completion requires the associated capsule and publication.')
def validate(p,ctx):
    require(name(p) in ctx['targets'] and present(witness(p))and present(p),'missing owner or marker')
    data=read(p)
    require(digest(p)==sha(pack(data))and digest(witness(p))==sha(pack(document(p,data,ctx))),'different owner, marker or request')
    return data
def absence(p):
    require(not present(witness(p)) and not any(present(p.parent/n)for n in EXISTING),'prior evaluation evidence')
def publish(p,x,ctx):
    require(name(p) in ctx['targets'],'foreign assignment')
    absence(p)
    cert=witness(p)
    data=pack(document(p,x,ctx))
    cert.parent.mkdir(parents=True,exist_ok=True)
    require(cert==witness(p),'moved proof')
    with cert.open('xb') as f:
        require(f.write(data)==len(data),'short ownership record')
        f.flush();os.fsync(f.fileno())
    require(witness(p)==cert and digest(cert)==sha(data),'bad ownership record')
    require(not any(present(p.parent/n)for n in EXISTING),'different publication')
    h=OLD(p,x)
    require(validate(p,ctx)==x and h==sha(pack(x)),'intent mismatch')
    return h
def check_late(mod,d,request):
    # Preflight the complete derived set before the evaluator may fill a missing file.
    seal=digest(d/'freeze.json');w=request['weights']
    require(request==dict(seal=seal,weights=w) and read(d/'freeze-proof.json')=={'digest':seal}
            and read(d/'freeze.json')['weights']==w,'freeze changed')
    cap=d/'evaluation.bin'
    require(present(cap),'unknown late measurement')
    data=cap.read_bytes()
    inputs,links,rows,frames=mod.unpack_dev(data,seal)
    score=dict(wins=sum(x['success']for x in rows),steps=sum(x['steps']for x in rows),
               bumps=sum(x['bumps']for x in rows),weights=w,tape=sha(pack(rows)),frames=frames)
    proof=dict(seal=seal,score=sha(pack(score)),capsule=sha(data))
    expected={'public.npz':sha(inputs),'links.json':sha(pack(links)),'dev.json':score['tape'],
              'score.json':proof['score'],'evaluation-proof.json':sha(pack(proof))}
    for n,h in expected.items():
        if present(d/n):require(digest(d/n)==h,'conflicting derived file '+n)
    return score
def checked(mod,d,ctx):
    p=d/lock.MARKERS[mod.__name__]
    require(name(p)in ctx['targets'],'unregistered measurement')
    if not present(witness(p)):
        absence(p)
        return
    q=validate(p,ctx)
    if p.name==LATE:
        require(not any(present(d/n)for n in [EARLY,'dev-capsule.json','dev-published.json']),'mixed evaluation')
        check_late(mod,d,q)
    else:
        require(not any(present(d/n)for n in [LATE,'evaluation.bin','evaluation-proof.json','links.json','public.npz']),'mixed evaluation')
        require(present(d/'dev-capsule.json'),'unknown early measurement')
        for n in ('dev.json','score.json','dev-published.json'):present(d/n)
        # once112 verifies caller binding, capsule, scores and existing publications before repair.
@contextlib.contextmanager
def install(mod,ctx):
    require(lock.reserve is OLD and mod.__name__ in lock.MARKERS,'unexpected evaluator')
    def cover(func):
        def evaluate(net,d):
            checked(mod,d,ctx)
            result=func(net,d)
            p=d/lock.MARKERS[mod.__name__]
            request=validate(p,ctx)
            require(result['weights']==request['weights'] and digest(d/'dev.json')==result['tape']
                    and digest(d/'score.json')==sha(pack(result)),'published measurements')
            if p.name==LATE:require(check_late(mod,d,request)==result and present(d/'evaluation-proof.json'),'late receipt')
            else:require(mod.verify(d,request)==result,'early receipt')
            return result
        return evaluate
    if mod.__name__=='once112':
        old=mod.make
        def factory(*args,**kwargs):return cover(old(*args,**kwargs))
        entry=patch.object(mod,'make',factory)
    else:entry=patch.object(mod,'durable_dev',cover(mod.durable_dev))
    with patch.object(lock,'reserve',lambda p,x:publish(p,x,ctx)),entry:yield
def merge(ctx,reported):
    """Use a surviving command report where present and return owner files only for missing destinations."""
    require(set(reported)<=set(ctx['targets']),'foreign reports')
    missing={}
    for f in sorted(ctx['targets']):
        p=D/f
        q=validate(p,ctx)
        w=witness(p)
        evidence=read(w)
        require(evidence==document(p,q,ctx),'corrupt owner')
        if f in reported:require(reported[f]==digest(p),'reported claim differs')
        else:missing[w]=evidence
    return missing
