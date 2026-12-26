"""Adversarial interruption and external witness cases. Artificial actions only."""
from scope112 import *
import cutlist112
import guided112 as g,issuedcheck112 as ic,intentfault112 as f,issuedtests112 as t
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/assignment-tests'/digest(ENTRY)[:10]
def test(mod):
    token=g.lock.MARKERS[mod.__name__]
    root=BASE/mod.__name__
    drv,args=f.branch(mod);key='-'.join([drv,*args])
    a,b,c=[root/k for k in ('done','interrupted','after')]
    ctx=t.context(key,[x/token for x in (a,b,c)])
    hints={k:[]for k in ctx['targets']}
    with f.mock(mod,root)as(evaluate,count):
        def run(fn):
            f.simulate(mod,root,fn,lambda:g.install(mod,ctx,g.prepare(mod,ctx,hints)))
        def fail(*_):
            evaluate(a)
            fn='seal' if mod is f.early else 'unpack_dev'
            initial=getattr(mod,fn)
            file=b/('dev-capsule.json' if mod is f.early else 'evaluation.bin')
            def stop(*args,**kw):
                h=initial(*args,**kw)
                if file.is_file():raise InterruptedError('fault')
                return h
            with patch.object(mod,fn,stop):evaluate(b)
        try:run(fail)
        except InterruptedError:pass
        else:raise ValueError('missing cut')
        require(count()==200 and (a/'score.json').exists()and not (b/'dev.json').exists(),'interruption')
        def resume(*_):
            for d in (a,b,c):evaluate(d)
        run(resume)
        require(count()==300,'repeat measurement')
        with patch.object(g.runner,'BASE',root/'attempts-root'):
            entries=list(g.archived(ctx))
            ready=g.prepare(mod,ctx,hints)
        proof,extra=ic.reconcile(ctx,entries,ready)
        require(len(extra)==2 and len(proof['reported'])==1 and len(proof['claims'])==3,'incomplete accounting')
        run(resume)
        require(count()==300,'resume repeated')
        bad={}
        def reject(label,fn):
            before=count()
            try:fn()
            except (ValueError,PermissionError)as e:bad[label]=[type(e).__name__,str(e)]
            else:raise AssertionError('missing refusal '+label)
            require(count()==before,'unexpected action')
        reject('duplicate',lambda:ic.reconcile(ctx,entries+entries,ready))
        def inaccessible():
            scan=Path.iterdir
            def refuse(path):
                if path==root/'attempts-root/attempts':raise PermissionError('synthetic denied directory')
                return scan(path)
            with patch.object(g.runner,'BASE',root/'attempts-root'),patch.object(Path,'iterdir',refuse):
                g.prepare(mod,ctx,hints)
        reject('inaccessible',inaccessible)
        require(bad['inaccessible']==['PermissionError','synthetic denied directory'],'scandir')
        reject('different-report',lambda:g.reports(ctx,[(p,dict(x,claims={}))for p,x in entries]))
        reject('different-seed',lambda:g.preflight(mod,dict(ctx,key=key+'-96102'),set(),hints))
        reject('different-signature',lambda:g.preflight(mod,dict(ctx,guard='invalid'),set(),hints))
        reject('wrong-owner',lambda:g.preflight(mod,dict(ctx,authority='invalid'),set(),hints))
        reject('changed-outside',lambda:g.preflight(mod,ctx,set(),hints,evidence={z:{'a':1}for z in ready}))
        reject('lost-outer',lambda:g.preflight(mod,ctx,set(),hints,evidence={}))
        def detached():
            with g.install(mod,ctx,ready):evaluate(a)
        reject('detached',detached)
        for label in ('report','empty-completion','stdout','done.json','sync/A/scores.json','observed.json','verified.json','outside','partial-reserve','other-owner','null-outside','null-stdout'):
            d=root/label.replace('/','-');p=d/token;path=root/'elsewhere'/d.name
            u=t.context(key,[p]);q=name(p)
            traces={q:[]}
            if mod is f.late:f.sample.freeze(d)
            def try_run():
                if label in ('report','empty-completion'):
                    now=utc()
                    r=dict(started=now,completed=now,key=key,authority=u['authority'],
                            claims={q:'destroyed'} if label=='report'else {})
                    save(path/'attempts'/(key+'-'+sha(now.encode())[:14]+'.json'),r)
                    with patch.object(g.runner,'BASE',path):ready2=g.prepare(mod,u,traces)
                else:
                    evidence=None
                    if label=='stdout':evidence={q:g.owner.document(p,{},u)}
                    elif label=='null-stdout':evidence={q:None}
                    elif label=='null-outside':save(g.booking(p),None)
                    elif label in ('outside','partial-reserve','other-owner'):
                        rec=g.owner.document(p,{},dict(u,key='alien')if label=='other-owner'else u)
                        save(g.booking(p),rec if label!='partial-reserve'else b'')
                    else:
                        save(path/label,{'previous':q});traces[q].append(path/label)
                    ready2=g.preflight(mod,u,set(),traces,evidence=evidence)
                raise AssertionError('passed preflight '+label)
            if label=='partial-reserve':
                try:try_run()
                except json.JSONDecodeError as ex:bad[label]=[type(ex).__name__,str(ex)]
                else:raise ValueError('partial accepted')
            else:
                reject(label,try_run)
                why='duplicate or missing assignment'if label=='report'else 'malformed outside witness'if label.startswith('null-')else 'external evidence of a prior measurement'
                require(bad[label]==['ValueError',why],'unexpected reason '+str(bad[label]))
            require(not p.exists()and not g.owner.witness(p).exists(),'wrote intent during refusal')
        require(count()==300 and len(bad)==21,'missing cases')
    return dict(calls=count(),proof=proof,rejected=bad)
def main():
    require(not BASE.exists(),'already tested')
    paths=[ENTRY,ic.ENTRY,g.ENTRY,g.owner.ENTRY,t.ENTRY,*f.DEPS]
    code={name(p):digest(p)for p in paths}
    with patch.object(g,'INDEX',BASE/'outside'):results={mod.__name__:test(mod)for mod in (f.early,f.late)}
    require(code=={name(p):digest(p)for p in paths},'changed')
    print(name(BASE),save(BASE/'verified.json',dict(results=results,code=code)))
if __name__=='__main__':main()
