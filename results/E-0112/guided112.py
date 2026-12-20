"""H-35 / M-50. Guard the signed invocation before it can enter any evaluator.
There is one reservation outside the output tree and an independent file next to the assignment.
A reservation alone cannot confirm a completed measurement. No scoring or learning on import.
"""
from scope112 import *
import cutlist112
import issued112 as owner,exclusive112 as runner,claim112 as lock
from unittest.mock import patch
import contextlib
ENTRY=Path(__file__)
INDEX=X/'checks/assigned-before-measurement'
BASE_INSTALL=lock.install
BASE_CHECK=owner.checked
def valid_context(ctx):
    targets=ctx['targets']
    require(isinstance(targets,set)and targets and ctx['key'] and ctx['authority'] and ctx['guard'],'unsigned')
    for f in targets:
        p=D/f
        require(name(p)==f and p.name in (owner.LATE,owner.EARLY),'noncanonical key')
        owner.normalized(p)
def booking(p):
    dest=INDEX/(sha(name(p).encode('utf-8'))+'.json')
    owner.normalized(dest)
    return dest
def publish(p,request,ctx):
    # Exclusive even if a different wrapper previously scheduled the very same target.
    require(name(p) in ctx['targets'],'unregistered reservation')
    dest=booking(p)
    owner.absence(p)
    dest.parent.mkdir(parents=True,exist_ok=True)
    require(dest==booking(p),'directory changed')
    payload=pack(owner.document(p,request,ctx))
    with dest.open('xb')as f:
        require(f.write(payload)==len(payload),'partial external reservation')
        f.flush();os.fsync(f.fileno())
    require(digest(dest)==sha(payload),'invalid external reservation')
def reports(ctx,entries):
    """Check all command records, even an empty claim on a completed invocation."""
    valid_context(ctx)
    seen={};sources={}
    for path,q in entries:
        require(name(path)not in sources and owner.present(path),'duplicate or missing command path')
        body=path.read_bytes()
        if path.suffix=='.log':
            lines=[s for s in body.splitlines()if s.startswith(b'INTENTS45')]
            require(lines==[b'INTENTS45 '+pack(q)],'wrong child record')
        else:require(body==pack(q),'changed command')
        require(q['authority']==ctx['authority'] and q['key']==ctx['key'],'foreign command')
        require(not(set(q['claims'])-ctx['targets']),'foreign claim')
        sources[name(path)]=sha(body)
        for f,h in q['claims'].items():
            require(f not in seen and owner.present(D/f)and digest(D/f)==h,'duplicate or missing assignment')
            seen[f]=h
    return seen,sources
def archived(ctx):
    token=ctx['key']
    p=runner.BASE/'attempts'
    owner.normalized(p)
    try:files=list(p.iterdir())
    except FileNotFoundError:
        require(runner.BASE!=X/'checks/exclusive-extra/36d6b98fc3','missing registry directory')
        files=[]
    for x in sorted(y for y in files if y.name.startswith(token+'-')and y.suffix=='.json'):
        require(owner.present(x),'missing command')
        row=read(x)
        require(row['started']<=row['completed']and x.name==token+'-'+sha(row['started'].encode())[:14]+'.json','command time')
        yield x,row
def preflight(mod,ctx,prior,summaries,*,evidence=None):
    """Eagerly inspect the full list and all external hints before the first action.
    With a child stdout witness, evidence maps each prior assignment to its unique signed event.
    """
    valid_context(ctx)
    require(set(summaries)==ctx['targets']and prior<=ctx['targets'],'unscoped evidence')
    if evidence is not None:require(set(evidence)<=ctx['targets'],'unscoped witness')
    ready={}
    for f in sorted(ctx['targets']):
        p=D/f
        require(p.name==lock.MARKERS[mod.__name__],'wrong evaluator')
        BASE_CHECK(mod,p.parent,ctx)
        completed=f in prior or any(owner.present(x) for x in summaries[f])
        if evidence is None:
            e=booking(p)
            stored=owner.present(e)
            ext=read(e)if stored else None
        else:
            stored=f in evidence
            ext=evidence.get(f)
        require(not stored or isinstance(ext,dict),'malformed outside witness')
        if owner.present(owner.witness(p)):
            request=owner.validate(p,ctx)
            require(ext==owner.document(p,request,ctx),'orphaned local evidence')
            if evidence is None:require(digest(e)==digest(owner.witness(p)),'reservation not canonical')
            ready[f]=digest(p)
        else:
            require(ext is None and not completed,'external evidence of a prior measurement')
    return ready
def prepare(mod,ctx,summaries):
    seen,sources=reports(ctx,archived(ctx))
    prior=ctx['targets'] if sources else set()
    ready=preflight(mod,ctx,prior,summaries)
    require(all(ready.get(f)==h for f,h in seen.items()),'claim mismatch')
    return ready
@contextlib.contextmanager
def install(mod,ctx,ready,*,emit=publish):
    """Install both protectors, check their actual hook identities before any call."""
    valid_context(ctx)
    require(set(ready)<=ctx['targets']and lock.install is BASE_INSTALL and owner.checked is BASE_CHECK,'unexpected owner')
    active=[]
    touched=set()
    @contextlib.contextmanager
    def coupled(module,claims):
        require(module is mod and not active,'wrong claim scope')
        with BASE_INSTALL(module,claims):
            active.append(module.save)
            try:yield
            finally:active.pop()
    def expect():
        require(len(active)==1 and active[0]is mod.save and lock.reserve is dual and lock.install is coupled,'inactive claim protection')
    def require_all(module,d,context):
        expect()
        require(module is mod and context is ctx,'unbound verification')
        p=d/lock.MARKERS[mod.__name__];f=name(p)
        require(f in ctx['targets']and f not in touched,'duplicate or unknown evaluation request')
        BASE_CHECK(module,d,context)
        if f in ready:require(owner.present(p)and digest(p)==ready[f],'previous capsule removed')
        else:require(not owner.present(p),'unexpected other owner')
        touched.add(f)
    with owner.install(mod,ctx):
        reserve=lock.reserve
        require(reserve is not owner.OLD,'reservation not installed')
        def dual(p,request):
            expect()
            require(name(p) in touched and name(p) not in ready,'wrong issuance')
            emit(p,request,ctx)
            return reserve(p,request)
        with patch.object(lock,'install',coupled),patch.object(lock,'reserve',dual),patch.object(owner,'checked',require_all):
            yield
        require(touched==ctx['targets'],'missing evaluation requests')
    require(lock.install is BASE_INSTALL and lock.reserve is owner.OLD and owner.checked is BASE_CHECK,'leaked hook')
