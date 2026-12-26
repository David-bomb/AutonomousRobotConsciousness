"""M-45. Model preemption just after the negative existence check. Synthetic inputs only."""
from scope112 import *
import cutlist112
import once112 as early,sealedfreeze112 as late,replayrisk112 as toy,claim112 as guard
from unittest.mock import patch
import contextlib,base64
ENTRY=Path(__file__);BASE=X/'checks/concurrent-intent'/digest(ENTRY)[:10]
def fake_capsule(net,home,seal):
    mock=[dict(name='synthetic-'+str(i),steps=1,success=1,commands='0',bumps=0)for i in range(100)]
    links=dict(tapes={r['name']:[i]for i,r in enumerate(mock)},cuts=[100])
    data=b'synthetic M-45'
    return dict(seal=seal,rides=mock,frames=dict(inputs=sha(data),indexes=sha(pack(links)),steps=100,batches=1,distinct=100),
        links=links,public=base64.b64encode(data).decode('ascii'))
def freeze(home):
    h=save(home/'freeze.json',dict(weights=toy.Net.code))
    save(home/'freeze-proof.json',dict(digest=h))
def conflict(mod,protect):
    trial='exclusive' if protect else 'previous'
    base=BASE/mod.__name__/trial;one=base/'one';two=base/'two'
    require(not base.exists(),'test generation exists')
    marker=guard.MARKERS[mod.__name__];calls=[];claims={};net=toy.Net()
    def capsule(*args):calls.append(100);return fake_capsule(*args)
    if mod is late:
        freeze(one);freeze(two)
    with toy.toy()as seen,patch.object(late.f,'net_digest',lambda n:n.code),patch.object(late,'capture_dev',capsule),(
                guard.install(mod,claims)if protect else contextlib.nullcontext()):
        def count():return seen['commands'] if mod is early else sum(calls)
        fit=early.make(dict(id='synthetic'),base,True)if mod is early else late.durable_dev
        before=mod.save;second=[]
        def race(path,x):
            if path==one/marker and not second:
                # The first caller is between the existence check and write. The second finishes.
                with patch.object(mod,'save',before):second.append(fit(net,one))
            return before(path,x)
        try:
            with patch.object(mod,'save',race):first=fit(net,one)
        except FileExistsError as e:
            require(protect and Path(e.filename)==one/marker,'unexpected refusal')
            denied=True
        else:
            require(not protect and first==second[0],'race was missed')
            denied=False
        n=count()
        require(fit(net,one)==second[0]and len(second)==1 and n==count()==(100 if protect else 200),'sequential read')
        require(fit(net,two)==second[0] and count()==n+100,'other destination')
        broken=base/'interrupted'
        if mod is late:freeze(broken)
        save(broken/marker,read(one/marker))
        try:fit(net,broken)
        except ValueError:pass
        else:raise ValueError('incomplete intent')
        require(count()==n+100,'interrupted call repeated')
        if protect:
            require(len(claims)==2 and all(digest(D/f)==h for f,h in claims.items()),'claim evidence')
            third=base/'cut-before-capsule'
            if mod is late:freeze(third)
            def stop(*args,**kw):raise InterruptedError('claimed but no trip')
            with (patch.object(early,'EVAL',stop) if mod is early else patch.object(late,'capture_dev',stop)):
                try:fit(net,third)
                except InterruptedError:pass
                else:raise ValueError('missing cut')
            try:fit(net,third)
            except ValueError:pass
            else:raise ValueError('second invocation')
            require(count()==n+100 and len(claims)==3,'duplicate after cut')
        return dict(first_commands=n,denied=denied,independent=count()-n,claims=claims,metrics=second[0])
def main():
    proof=BASE/'verified.json'
    deps=[ENTRY,guard.ENTRY,early.ENTRY,late.HERE,toy.ENTRY,Path(cutlist112.__file__),X/'scope112.py']
    inputs={name(f):digest(f)for f in deps}
    if not proof.exists():
        records={}
        for mod in (early,late):
            left=conflict(mod,False);right=conflict(mod,True)
            require(left['metrics']==right['metrics'],'changed result')
            records[mod.__name__]=dict(previous=left,exclusive=right)
        save(proof,dict(files=inputs,records=records,scope='Controlled preemption. No evidence of a duplicate execution on historical measurements.'))
    rec=read(proof);require(rec['files']==inputs,'test dependency')
    for key in guard.MARKERS:
        d=rec['records'][key]
        require(d['previous']['first_commands']==200 and d['exclusive']['first_commands']==100 and
                 d['exclusive']['denied'] and d['previous']['metrics']==d['exclusive']['metrics'],'checks')
        require(all(digest(D/k)==v for k,v in d['exclusive']['claims'].items()),'old intents')
    print(name(BASE),digest(proof),[(k,v['previous']['first_commands'],v['exclusive']['first_commands']) for k,v in rec['records'].items()])
if __name__=='__main__':main()
