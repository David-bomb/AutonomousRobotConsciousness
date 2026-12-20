"""M-42. Fault injection on synthetic copies. No policy, map or dev evaluation."""
from scope112 import *
import cutlist112,once112 as safe,replayrisk112 as old,copy
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/trial-atomic'/digest(ENTRY)[:10]
def run():
    source=old.BASE/'verified.json';raw=read(source);owner=dict(protocol='synthetic')
    require(raw['method']==digest(Path(safe.original.__file__)) and raw['entry']==digest(old.ENTRY),'original reproduction')
    if (BASE/'verified.json').is_file():
        s=read(BASE/'verified.json')
        require(s['fix']==digest(safe.ENTRY)and s['baseline']==digest(source),'wrong code')
        print('existing',s['results']);return
    with old.toy()as calls:
        r=old.Net()
        def stop():raise InterruptedError('synthetic cut')
        a=BASE/'normal';b=BASE/'cut'
        once=safe.make(owner,BASE,True)
        x=once(r,a)
        require(calls==raw['before']and x==raw['result']==once(r,a)and calls==raw['before'],'normal')
        try:safe.make(owner,BASE,True,stop)(r,b)
        except InterruptedError:pass
        else:raise ValueError('missed interrupt')
        require((b/'dev-capsule.json').is_file() and not (b/'dev.json').exists(),'controlled timing')
        require(x==once(r,b)==once(r,b)and calls==raw['after'],'resumed')
        panel=safe.original.course.assess_rows('dev')
        key=read(b/'dev-start.json');failed={}
        def fail(k,fn):
            try:fn()
            except ValueError as ex:failed[k]=str(ex)
            else:raise ValueError('accepted '+k)
        for f in ('weights','panel','owner','kernel','names','driver','folder'):
            fail(f,lambda:safe.verify(b,dict(key,**{f:'wrong'}),True))
        for f in ('dev-capsule.json','dev.json','score.json','dev-published.json','start'):
            d=BASE/('counter-'+f)
            new=safe.key(d,owner,r.code,panel);save(d/'dev-start.json',new)
            if f!='start':
                if f=='dev-capsule.json':save(d/f,read(b/f))
                else:
                    safe.seal(d,new,read(b/'dev.json'))
                    save(d/f,{'unrelated':True})
            fail(f,lambda:once(r,d))
            require(not (d/('score.json'if f=='dev.json'else'dev.json')).exists(),'partial side effect')
        d=BASE/'bad-rows';new=safe.key(d,owner,r.code,panel)
        save(d/'dev-start.json',new)
        bad=copy.deepcopy(read(b/'dev-capsule.json'))
        bad['body']['binding']=sha(pack(new));bad['body']['rows'][2]['success']=0
        save(d/'dev-capsule.json',bad)
        fail('altered',lambda:once(r,d))
        require(calls==raw['after']and len(failed)==13,'unexpected commands')
        result=dict(baseline=digest(source),test=digest(ENTRY),fix=digest(safe.ENTRY),
           results=dict(total=calls,original=raw['after'],per_launch=raw['before'],rejected=failed,
           normal=digest(a/'dev-published.json'),cut=digest(b/'dev-published.json'),common=x))
        print(name(BASE),save(BASE/'verified.json',result),calls,len(failed))
if __name__=='__main__':run()
