"""M-50, M-57. Isolated reports, synthetic log streams, no project policies.
Tests external/report reconciliation, eager capsule rejection and child log coverage.
"""
from scope112 import *
import cutlist112
import childlogs112 as worker,readyeval112 as ready,intentfault112 as f,issuedtests112 as fixture
import contextlib,copy
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/assignment-integration'/digest(ENTRY)[:10]
ic=worker.ic;ct=ic.ct;g=ic.g
early=f.early;late=f.late
SYNTH='synthetic-authority'
def reject(fn,reason=None):
    try:fn()
    except (ValueError,FileNotFoundError)as exc:
        require(reason is None or reason in str(exc),'wrong reason '+str(exc))
        return [type(exc).__name__,str(exc)[:155]]
    raise AssertionError('missing refusal')
@contextlib.contextmanager
def area(root):
    require(root.is_relative_to(BASE)and not root.exists(),'isolated root only')
    def publication(token,h):
        p=D/token
        require(p.is_relative_to(root)and digest(p)==h,'synthetic only')
        if p.name==g.owner.EARLY:return ready.inspect(p,read(p))
        return g.owner.check_late(late,p.parent,read(p))
    with patch.multiple(ct,BASE=root/'primary',ROOTS=root/'children',publication=publication),(
          patch.multiple(g.runner,BASE=root/'attempts-root',validate=lambda:SYNTH)),(
          patch.object(g,'INDEX',root/'index')),patch.object(ic,'BASE',root/'proof'):
        yield
def isolated(mode):
    p=BASE/mode
    with area(p),f.mock(late,p)as(ev,count):
        d=p/'X';token=d/g.owner.LATE
        key='progressive112-run-6'
        ctx=fixture.context(key,[token]);hints={name(token):[]}
        def task(*_):
            ev(d)
            if mode=='recovered':raise InterruptedError('artificial cut')
        try:f.simulate(late,p,task,lambda:g.install(late,ctx,g.prepare(late,ctx,hints)))
        except InterruptedError:require(mode=='recovered','unplanned')
        require(count()==100,'wrong baseline')
        known=g.prepare(late,ctx,hints)
        if mode=='recovered':
            f.simulate(late,p,lambda *_:ev(d),lambda:g.install(late,ctx,known))
        require(count()==100,'rescored')
        states=[(ctx,list(g.archived(ctx)),known,{name(token):g.booking(token)})]
        with patch.object(ct,'expected',lambda k:(key,ctx['targets'])):
            ic.confirm('6',states)
        proof=read(ic.BASE/'6.json')
        require(proof['supplemental']==(mode=='recovered')and (ct.BASE/'6.json').exists()==(mode=='direct'),'receipt class')
        foreign=copy.deepcopy(states)
        foreign[0][3][name(token)]=g.owner.witness(token)
        refused=reject(lambda:ic.verify_external(ctx,foreign[0][3]),'external evidence')
        return dict(proof=digest(ic.BASE/'6.json'),attribution=proof['supplemental'],commands=count(),foreign=refused)
def mixed(label):
    root=BASE/label
    with area(root),f.mock(early,root)as(ev,count):
        panel=early.original.course.assess_rows('dev');w=f.toy.Net().code
        owner=dict(caller='artificial')
        a,b=[root/t for t in ('new','issued')]
        p=b/g.owner.EARLY
        ctx=fixture.context('seedguard112-measure-roots',[a/g.owner.EARLY,p])
        k=early.key(b,owner,w,panel)
        g.publish(p,k,ctx);g.owner.publish(p,k,ctx)
        rows=[dict(name=z['name'],steps=1,success=1,commands='0',bumps=0)for z in panel]
        body=dict(binding=digest(p),rows=rows,score=early.metrics(rows,w))
        if label=='foreign-names':body['rows'][0]['name']='synthetic-foreign';body['score']=early.metrics(body['rows'],w)
        if label=='bad-binding':body['binding']='unbound'
        if label=='bad-score':body['score']['wins']-=1
        cap=dict(body=body,sha256=sha(pack(body)))
        if label in ('no-preflight','bad-capsule'):cap['sha256']='damaged'
        save(b/'dev-capsule.json',cap)
        if label=='missing-publication':
            save(b/'dev.json',rows);save(b/'score.json',body['score'])
        if label.startswith('foreign-')and label!='foreign-names':save(b/label[8:],dict(other=True))
        before={x.name:digest(x) for x in b.iterdir()}
        hints={s:[]for s in ctx['targets']}
        known=g.prepare(early,ctx,hints)
        require(known=={name(p):digest(p)},'setup')
        def check():
            if label!='no-preflight':
                expected=owner if label!='owner'else{'caller':'other'}
                ready.all_prior(ctx,known,expected,panel,lambda _:w if label!='weights'else'other',True)
            require(before=={x.name:digest(x)for x in b.iterdir()},'preflight changed files')
            with g.install(early,ctx,known),g.lock.install(early,{}):
                ev(a);ev(b)
        if label in ('missing-publication','missing-all'):
            check();require(count()==100 and early.verify(b,k)==body['score'],'failed repair')
            return dict(calls=count(),verification=digest(b/'dev-published.json'))
        error=reject(check)
        require(count()==(100 if label=='no-preflight'else 0)and before=={x.name:digest(x)for x in b.iterdir()},'early action')
        if label!='no-preflight':require(not a.exists()and not g.owner.witness(a/g.owner.EARLY).exists()and
                not g.booking(a/g.owner.EARLY).exists(),'new assignment before refusal')
        return dict(calls=count(),error=error)
def line(k,row):return k.encode()+b' '+pack(row)+b'\n'
def child_spec(seed):
    return fixture.context('seedguard112-one-roots-'+seed,[D/f for f in worker.names(seed)])
def worker_file(seed,j=0):return ct.ROOTS/(seed+'-2000-01-01T10-30-0'+str(j)+'.log')
def emulate(seed,label):
    ctx=child_spec(seed);order=worker.names(seed)
    spec={'key':ctx['key'],'authority':SYNTH}
    owner=dict(caller='artificial')
    with f.toy.toy()as calls:
        actor=f.toy.Net()
        with g.install(early,ctx,{},emit=lambda *_:None),g.lock.install(early,{}):
            ev=early.make(owner,ct.ROOTS/seed,True)
            for x in order:ev(actor,(D/x).parent)
        require(calls['commands']==300,'worker commands')
    tokens=[read(g.owner.witness(D/i))for i in order]
    claims={j:digest(D/j)for j in order}
    pieces=[line('OWNER50',r) for r in tokens];report=line('INTENTS45',dict(spec,claims=claims))
    if label=='empty':return [b'']
    if label=='partial':return [b'OWNER50 {']
    if label=='missing-owner':pieces.pop()
    if label=='duplicate-owner':pieces+=pieces[:1]
    if label=='duplicate-report':report+=report
    if label=='wrong-seed':pieces[0]=line('OWNER50',dict(tokens[0],key=ctx['key']+'x'))
    if label=='wrong-report':report=line('INTENTS45',dict(spec,claims={}))
    if label=='swap':pieces[0],pieces[1]=pieces[1],pieces[0]
    if label=='early-report':return [report+b''.join(pieces)]
    if label=='empty-on-resume':return [b''.join(pieces),line('INTENTS45',dict(spec,claims={}))]
    if label=='split':return [pieces[0],b''.join(pieces[1:])+line('INTENTS45',dict(spec,claims={i:claims[i]for i in order[1:]}))]
    if label=='cut':report=b''
    return [b''.join(pieces)+report]
def launch(key,claims):
    stamp=utc();row=dict(authority=SYNTH,key=key,claims=claims,started=stamp,completed=stamp)
    dest=g.runner.BASE/'attempts'/(key+'-'+sha(stamp.encode())[:14]+'.json')
    save(dest,row)
    return dest,row
def children(label):
    root=BASE/('child-'+label)
    with area(root):
        targets=set();snap={};sets=[]
        for seed in ('96101','96102'):
            cur=label if seed=='96101'else'complete'
            for j,data in enumerate(emulate(seed,cur)):save(worker_file(seed,j),data)
            ctx=child_spec(seed);targets.update(ctx['targets'])
            if cur in ('empty','partial','missing-owner','duplicate-owner','duplicate-report','wrong-seed','wrong-report','swap','early-report'):
                return dict(refusal=reject(lambda:worker.read_all(ctx)))
            rec=worker.read_all(ctx);snap[seed]=rec
            entries=[]if cur=='omitted-report'else rec['records']
            proof=g.preflight(early,ctx,set(),{q:[]for q in ctx['targets']},evidence=rec['owners'])
            sets.append((ctx,entries,proof,rec['where']))
        k='seedguard112-measure-roots';p=root/'other/A/B01/dev-start.json'
        ctx=fixture.context(k,[p]);targets.update(ctx['targets'])
        with f.toy.toy()as calls,g.install(early,ctx,{}),g.lock.install(early,{}):
            early.make(dict(caller='artificial'),root,True)(f.toy.Net(),p.parent)
        claims={name(p):digest(p)}
        launch('seedguard112-branch-roots',{})
        sets.append((ctx,[launch(k,claims)],claims,{name(p):g.booking(p)}))
        if label=='changed-after-scan':
            save(worker_file('96101',1),b'extra\n')
        with patch.object(ct,'expected',lambda mode:(k,targets)):
            if label in ('omitted-report','changed-after-scan'):
                return dict(refusal=reject(lambda:worker.confirm('roots',sets,snap),'incomplete or changed worker log'))
            worker.confirm('roots',sets,snap)
        doc=read(ic.BASE/'roots.json')
        require(doc['count']==7 and doc['supplemental']==(label in ('cut','empty-on-resume','split')),'classification')
        return dict(declaration=doc['declaration'],recovered=len(doc['groups'][child_spec('96101')['key']]['restored']))
def run():
    require(not BASE.exists(),'already used')
    paths=[ENTRY,worker.ENTRY,ready.ENTRY,ic.ENTRY,g.ENTRY,g.owner.ENTRY,fixture.ENTRY,*f.DEPS]
    code={name(p):digest(p) for p in paths}
    outcomes={k:isolated(k)for k in ('direct','recovered')}
    mixed_cases={k:mixed(k)for k in ('no-preflight','bad-capsule','bad-binding','bad-score','foreign-names','foreign-score.json',
                     'foreign-dev.json','foreign-dev-published.json','missing-publication','missing-all','owner','weights')}
    workers={k:children(k)for k in ('complete','split','cut','empty-on-resume','empty','partial','missing-owner',
                                   'duplicate-owner','duplicate-report','wrong-seed','wrong-report','swap','early-report','omitted-report','changed-after-scan')}
    require(all(digest(D/n)==h for n,h in code.items()),'software changed')
    print(name(BASE),save(BASE/'verified.json',dict(records=outcomes,mixed=mixed_cases,worker=workers,code=code)))
if __name__=='__main__':run()
