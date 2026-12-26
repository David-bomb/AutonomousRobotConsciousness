"""M-56. Exercise the stream read and installation edges, without evaluating M1."""
from scope112 import *
import cutlist112
import traceguard112 as t,restorechecks112 as audit
from unittest.mock import patch
import copy
s=t.fix.learn;sf=t.sf
ENTRY=Path(__file__);BASE=X/'checks/trace-dispatch'/digest(ENTRY)[:10]
def identity():
    return (s.obtain,s.install,s.commit,sf.ORIG_OBTAIN,sf.verify_trace,sf.f.checked_eval,
        sf.f.one_dev,sf.f.record_steps,t.fix.donor.obtain,s.torch.optim.Adam.load_state_dict)
def run():
    require(not BASE.exists(),'already tested')
    paths=[ENTRY,t.ENTRY,audit.ENTRY,sf.HERE,X/'liveorigin112.py',X/'freeze112.py',*[X/(n+'112.py')for n in audit.CODES]]
    files={name(p):digest(p)for p in paths}
    s.setup()
    layout=audit.read_layout()
    base=identity();saved=s.globals_rng();signature=s.fingerprint(saved)
    outcome={}
    for mode in ('outer-fix','outer-trace','compatible','changed-log','bad-receiver','extra-field'):
        events=[]
        ref,cfg=audit.release('M1','9')
        original=t.fix.parts(ref[1]);log=sf.verify_trace(ref)
        dest,q=audit.receiver(cfg,layout)
        if mode=='bad-receiver':q.rng['foreign']=s.random.Random(3)
        def snap():return t.fix.parts(s.full(dest,q,{}))
        before=snap()
        try:
            if mode=='outer-fix':
                with t.fix.install(events),sf.hooks():
                    data,_=audit.release('M1','9')
                    s.install(dest,q,data[1])
            elif mode=='outer-trace':
                with sf.hooks(),t.fix.install(events):raise AssertionError('unsafe order')
            else:
                with t.install(events):
                    check=sf.verify_trace
                    def trace(res):
                        if mode=='changed-log':
                            meta,st,tape,extra=res;copy_=copy.deepcopy(extra)
                            copy_['optimizer_trace'][-1]['step']+=1
                            return check((meta,st,tape,copy_))
                        return check(res)
                    with patch.object(sf,'verify_trace',trace):
                        data,_=audit.release('M1','9')
                        if mode=='extra-field':data[1]['queue']['untrusted']=True
                        sent=t.fix.parts(data[1])
                        try:h=s.install(dest,q,data[1])
                        finally:require(t.fix.parts(data[1])==sent,'mutated source')
                        require(t.fix.parts(s.full(dest,q,h))==original,'changed restoration')
                        require(check(data)==log and len(log)==34,'log mismatch')
        except ValueError as ex:
            reason={'outer-fix':'no confirmed read','outer-trace':'unrecognized restoration',
                    'changed-log':'trace receipt','bad-receiver':'queue binding','extra-field':'unverified or changed generation'}
            require(mode in reason and reason[mode]==str(ex) and not events and snap()==before,'wrong refusal '+mode+' '+str(ex))
            outcome[mode]=dict(refusal=str(ex),unchanged=True)
        else:
            require(mode=='compatible'and events==[ref[0]['semantic']],'wrong acceptance')
            outcome[mode]=dict(trace=sha(pack(log)),steps=len(log),receipt=s.receipt(ref[0]))
        finally:s.apply_rng(saved)
        require(base==identity() and signature==s.fingerprint(s.globals_rng()) and t.fix.parts(ref[1])==original,'leaked hook or RNG')
    require(all(digest(D/n)==h for n,h in files.items()),'source change')
    print(name(BASE),save(BASE/'verified.json',dict(records=outcome,code=files,ledger=audit.SIGNED['9'],
          scope='M1 A. Reader, trace validator and install only. No evaluation, fit or assumption of an interrupted real launch.')))
if __name__=='__main__':run()
