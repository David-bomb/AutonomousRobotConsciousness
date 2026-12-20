"""Synthetic regressions for durable measurement ownership. No policy, real data or optimizer is run."""
from scope112 import *
import cutlist112,issued112 as guard
import contextlib,subprocess,time
from unittest.mock import patch
ENTRY=Path(__file__)
BASE=X/'checks/durable-owner'/digest(ENTRY)[:10]
def context(key,paths):
    return dict(authority='synthetic-authority',key=key,guard=digest(guard.ENTRY),targets={name(p)for p in paths})
def file_race(side):
    require(side in ('a','b'),'bad trial')
    p=BASE/'race'
    for i in range(12):
        d=p/str(i);t=d/'artificial'/[guard.EARLY,guard.LATE][i%2]
        ctx=context('race',[t]);v={'case':i}
        save(d/(side+'-ready.json'),True)
        start=time.monotonic()
        while not all((d/(q+'-ready.json')).is_file()for q in 'ab'):
            require(time.monotonic()<90,'timeout')
            time.sleep(.005)
        try:h=guard.publish(t,v,ctx)
        except (ValueError,FileExistsError)as exc:
            if isinstance(exc,ValueError):require(str(exc)=='prior evaluation evidence','unexpected conflict '+str(exc))
            h=None
        save(d/(side+'-finished.json'),dict(receipt=h))
def parallel():
    processes=[subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(ENTRY),side],
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))for side in 'ab']
    require([p.wait()for p in processes]==[0,0],'race worker')
    result=[]
    for i in range(12):
        d=BASE/'race'/str(i);t=d/'artificial'/[guard.EARLY,guard.LATE][i%2]
        ctx=context('race',[t])
        require(guard.validate(t,ctx)==dict(case=i),'residue')
        claims=[read(d/(s+'-finished.json'))['receipt']for s in 'ab']
        require(claims.count(digest(t))==claims.count(None)==1,'wrong owners')
        result.append(dict(receipt=digest(guard.witness(t)),claims=claims))
    return result
def trial(f,mod):
    root=BASE/mod.__name__;marker=f.lock.MARKERS[mod.__name__]
    drv,args=f.branch(mod);key='-'.join([drv,*args])
    a,b,c=[root/k for k in ('done','interrupted','after')]
    ctx=context(key,[x/marker for x in (a,b,c)])
    copies={}
    with f.mock(mod,root)as(evaluate,count):
        def run(fn):f.simulate(mod,root,fn,lambda:guard.install(mod,ctx))
        def cut(*_):
            copies['first']=evaluate(a)
            initial=mod.save
            def stop(p,x):
                h=initial(p,x)
                if p.parent==b and p.name in ('evaluation.bin','dev-capsule.json'):raise InterruptedError('fault')
                return h
            with patch.object(mod,'save',stop):evaluate(b)
        try:run(cut)
        except InterruptedError:pass
        else:raise ValueError('missing cut')
        require(count()==200 and (a/'score.json').exists()and not (b/'dev.json').exists(),'interruption')
        def resume(*_):
            for d in (a,b):
                require(evaluate(d)==copies['first']and count()==200,'repeat after cut')
            require(evaluate(c)==copies['first']and count()==300,'third assignment')
        run(resume)
        require(count()==300,'more actions')
        report,=list((root/'attempts-root/attempts').glob('*.json'))
        claims=read(report)['claims']
        require(set(claims)=={name(c/marker)},'unknown work')
        extra=guard.merge(ctx,claims)
        require(set(extra)=={guard.witness(d/marker)for d in (a,b)},'did not recover prior ownership')
        union=claims.copy()
        for p,row in extra.items():
            require(not set(row['claims'])&set(union)and read(p)==row,'double claim')
            union.update(row['claims'])
        require(not guard.merge(ctx,union) and set(union)==ctx['targets'],'bad accounting')
        refused={}
        def reject(label,fn):
            before=count()
            refused[label]=f.denied(fn)
            require(count()==before,'unexpected action')
        for k in ('key','guard','authority'):
            reject('mismatch-'+k,lambda:guard.merge(dict(ctx,**{k:'wrong'}),claims))
        reject('foreign-target',lambda:guard.merge(ctx,{'other':'1'}))
        reject('bad-hash',lambda:guard.merge(ctx,{name(c/marker):'0'}))
        q=read(a/marker)
        stage='dev-capsule.json' if mod is f.early else 'evaluation.bin'
        proof='dev-published.json' if mod is f.early else 'evaluation-proof.json'
        foreign=guard.witness(a/marker)
        for label in ('only-proof','only-owner','only-marker','owner-marker','foreign-owner','wrong-network',
                      'foreign-score','foreign-proof','bad-capsule','incomplete-owner','foreign-folder'):
            d=root/label;p=d/marker;area=context(key,[p]);w=guard.witness(p)
            d.mkdir(parents=True,exist_ok=False)
            if mod is f.late:f.sample.freeze(d)
            payload=q if mod is f.late else dict(q,folder=name(d))
            if label=='only-proof':save(d/proof,(a/proof).read_bytes())
            elif label=='incomplete-owner':save(w,b'{')
            elif label=='only-owner':save(w,guard.document(p,payload,area))
            elif label=='only-marker':save(p,payload)
            else:
                if label=='foreign-folder':payload=q
                if label=='wrong-network':payload=dict(payload,weights='different')
                save(p,payload)
                if label=='foreign-owner':save(w,foreign.read_bytes())
                else:save(w,guard.document(p,payload,area))
                if label!='owner-marker':
                    if label=='bad-capsule':save(d/stage,b'bad')
                    elif mod is f.late:save(d/stage,(a/stage).read_bytes())
                    else:f.early.seal(d,payload,read(a/'dev.json'))
                if label=='foreign-score':save(d/'score.json',{'wrong':True})
                if label=='foreign-proof':save(d/proof,{'wrong':True})
                if label=='foreign-folder'and mod is f.late:
                    # Explicit location is the independent owner receipt; a late marker alone is portable.
                    area=context(key,[a/marker])
            before={name(p):digest(p) for p in d.iterdir()if p.is_file()}
            with guard.install(mod,area),f.lock.install(mod,{}):
                reject(label,lambda:evaluate(d))
            require(before=={name(p):digest(p)for p in d.iterdir()if p.is_file()},'wrote during refusal '+label)
        require(count()==300 and len(refused)==16,'insufficient refusals')
    return dict(original=claims,supplement={name(k):digest(k)for k in extra},accounted=union,records=count(),rejected=refused)
def main():
    import intentfault112 as f
    old=f.BASE/'verified.json'
    require(digest(old)=='e80a994f3b5fd5adcd543deeedc895085c476dae8b6947f2181865fdd5416720','reference')
    require(not BASE.exists(),'already run')
    files={name(q):digest(q)for q in [ENTRY,guard.ENTRY,old,*f.DEPS]}
    cases={mod.__name__:trial(f,mod)for mod in (f.early,f.late)}
    races=parallel()
    require(all(digest(D/k)==v for k,v in files.items()),'source drift')
    print(name(BASE),save(BASE/'verified.json',dict(sources=files,tests=cases,races=races,
         scope='Synthetic attribution and failure handling only. No historical claim.')),len(races),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:file_race(sys.argv[1])
    else:main()
