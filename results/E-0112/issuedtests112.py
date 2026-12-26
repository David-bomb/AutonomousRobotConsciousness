"""Synthetic regressions for durable measurement ownership. No policy, real data or optimizer is run."""
from scope112 import *
import cutlist112,issued112 as guard
import contextlib,subprocess,time,traceback
import types,stat
from unittest.mock import patch
ENTRY=Path(__file__)
BASE=X/'checks/durable-owner'/digest(ENTRY)[:10]
def reason(exc):
    return dict(error=type(exc).__name__,args=repr(exc.args),filename=str(getattr(exc,'filename','')),
        errno=getattr(exc,'errno',None),winerror=getattr(exc,'winerror',None),trace=traceback.format_exc())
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
            require(not any((p/(q+'-failure.json')).exists()for q in 'ab'),'peer failure')
            require(time.monotonic()-start<90,'timeout')
            time.sleep(.005)
        refused=None
        try:h=guard.publish(t,v,ctx)
        except (ValueError,FileExistsError)as exc:
            refused=reason(exc)
            if isinstance(exc,ValueError):
                require(str(exc)=='prior evaluation evidence','unexpected conflict '+str(exc))
            else:
                require(exc.filename is not None and Path(exc.filename)==guard.witness(t),'unexpected file collision')
            h=None
        save(d/(side+'-finished.json'),dict(receipt=h,refusal=refused))
def parallel():
    p=BASE/'race';p.mkdir()
    with contextlib.ExitStack()as stack:
        processes={}
        for side in 'ab':
            logfile=stack.enter_context((p/(side+'.log')).open('xb'))
            processes[side]=subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(ENTRY),side],
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdout=logfile,stderr=subprocess.STDOUT)
        codes={side:proc.wait()for side,proc in processes.items()}
    save(p/'processes.json',dict(codes=codes,logs={side:digest(p/(side+'.log'))for side in codes}))
    require(codes=={'a':0,'b':0},'race worker '+str(codes))
    result=[]
    for i in range(12):
        d=BASE/'race'/str(i);t=d/'artificial'/[guard.EARLY,guard.LATE][i%2]
        ctx=context('race',[t])
        require(guard.validate(t,ctx)==dict(case=i),'residue')
        row={s:read(d/(s+'-finished.json')) for s in 'ab'}
        claims=[x['receipt']for x in row.values()]
        require(claims.count(digest(t))==claims.count(None)==1,'wrong owners')
        require(all((x['receipt'] is None)==(x['refusal']is not None) for x in row.values()),'no refusal')
        result.append(dict(receipt=digest(guard.witness(t)),claims=claims,results=row))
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
def path_checks():
    actual=BASE/'once112/done/dev-start.json'
    base=Path.lstat
    refused={}
    for fault in ('link','junction','denied','redirect'):
        def fake_lstat(p):
            if p==actual.parent:
                if fault=='denied':raise PermissionError('synthetic denial')
                if fault in ('link','junction'):
                    return types.SimpleNamespace(st_mode=stat.S_IFLNK if fault=='link'else stat.S_IFDIR,
                        st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT if fault=='junction'else 0)
            return base(p)
        with patch.object(Path,'lstat',fake_lstat),(
                patch.object(Path,'resolve',lambda p,strict:p.parent/'other')if fault=='redirect'else contextlib.nullcontext()):
            try:guard.normalized(actual)
            except (ValueError,PermissionError)as exc:refused[fault]=str(exc)
            else:raise ValueError('unsafe path accepted')
    for suffix in ('..','a.','b ','named:stream'):
        try:guard.normalized(BASE/'uncreated'/suffix/'dev-start.json')
        except ValueError as exc:refused[suffix]=str(exc)
        else:raise ValueError('bad suffix accepted')
    guard.normalized(actual)
    require(len(refused)==8,'negative set')
    return refused
def main():
    import intentfault112 as f
    old=f.BASE/'verified.json'
    require(digest(old)=='e80a994f3b5fd5adcd543deeedc895085c476dae8b6947f2181865fdd5416720','reference')
    require(not BASE.exists(),'already run')
    files={name(q):digest(q)for q in [ENTRY,guard.ENTRY,old,*f.DEPS]}
    cases={mod.__name__:trial(f,mod)for mod in (f.early,f.late)}
    paths=path_checks()
    save(BASE/'before-race.json',dict(sources=files,tests=cases,paths=paths))
    races=parallel()
    require(all(digest(D/k)==v for k,v in files.items()),'source drift')
    print(name(BASE),save(BASE/'verified.json',dict(sources=files,tests=cases,races=races,paths=paths,workers=digest(BASE/'race/processes.json'),
         scope='Synthetic attribution and failure handling only. No historical claim.')),len(races),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        key=sys.argv[1]
        require(key in ('a','b'),'bad trial')
        try:file_race(key)
        except Exception as exc:
            save(BASE/'race'/(key+'-failure.json'),reason(exc))
            raise
    else:main()
