"""M-52. Verify complete early loads on detached controls; no policy forward pass or optimizer update."""
from scope112 import *
import cutlist112
import earlyclocks112 as obs,completeadam112 as guard
import copy
s=obs.s
ENTRY=Path(__file__)
BASE=X/'checks/complete-early-adam'/digest(ENTRY)[:10]
def extra(st,kind):
    if kind in ('empty','missing','fraction','stale'):return obs.broken(st,kind)
    z=copy.deepcopy(st)
    state=z['adam']['state'];group=z['adam']['param_groups'][0]
    if kind=='nan':state[0]['exp_avg'].flatten()[0]=float('nan')
    elif kind=='negative':state[0]['exp_avg_sq'].flatten()[0]=-1
    elif kind=='dtype':state[0]['step']=state[0]['step'].double()
    elif kind=='reorder':group['params'].reverse()
    elif kind=='reuse':group['params'][1]=0
    elif kind=='shape':state[0]['exp_avg']=s.torch.tensor([1.])
    elif kind=='missing-field':del state[0]['exp_avg']
    elif kind=='unexpected':state[0]['extra']=1
    else:raise ValueError(kind)
    return z
def exercise():
    orig=obs.BASE/'original.json';old=obs.BASE/'old.json'
    require(digest(orig)=='b1531b68ec4cb9931db2edf7a1cc95d213f65029d9f86e3c61bd277406087154'and
        digest(old)=='7d2ba9d023ad3b324c1997076334a0c125e4139bd296328b010076147f7be4f1','prior checks')
    files={name(q):digest(q)for q in [ENTRY,guard.ENTRY,obs.ENTRY,orig,old,*obs.base.components()]}
    s.setup()
    expected=read(orig)['subjects']['A']['records'];accepted={};rejected={}
    for k in ('S1','U80','Lambda6','low5','normal5','adapt1','B12'):
        def make():
            s.setup()
            if k in ('S1','U80'):return s.model('sarsa',trace=k=='U80')
            return s.model('grpo')
        st,rec=obs.state(s.ROOT,'A',k)
        require(expected[k]['components']==rec,'generation')
        only=k=='Lambda6'
        initial=s.fingerprint(st)
        with obs.base.install():
            ref=make()
            s.apply(ref,st,only)
            exact=s.fingerprint(s.capture(ref))
        with guard.install(),obs.base.install():
            require(s.apply is guard.checked,'wrong active loader')
            live=make()
            if k in ('U80','low5'):
                failures={}
                for x in ('empty','missing','fraction','stale','nan','negative','dtype','reorder','reuse','shape','missing-field','unexpected'):
                    v=extra(st,x);h=s.fingerprint(v);prior=s.fingerprint(s.capture(live))
                    try:s.apply(live,v)
                    except ValueError as exc:failures[x]=str(exc)
                    else:raise ValueError('accepted '+x)
                    require(s.fingerprint(v)==h and s.fingerprint(s.capture(live))==prior,'mutation after refusal '+x)
                rejected[k]=failures
            # Dict insertion order is not parameter order and is intentionally not restricted.
            if not only:
                reordered=copy.deepcopy(st)
                reordered['adam']['state']=dict(reversed(list(st['adam']['state'].items())))
                guard.full(live,reordered)
            s.apply(live,st,only)
            require(s.fingerprint(st)==initial and s.fingerprint(s.capture(live))==exact and
                len(live.optim.state)==(0 if only else 10),'valid load differs')
            accepted[k]=dict(only_weights=only,installed=exact,source=initial,clocks=len(live.optim.state))
    require(sum(len(r)for r in rejected.values())==24 and len(accepted)==7 and
        all(digest(D/n)==h for n,h in files.items()),'incomplete controls')
    print(name(BASE),save(BASE/'verified.json',dict(sources=files,accepted=accepted,rejected=rejected,
          scope='Only the original complete early transfers. No gradient, optimizer step or evaluation.')))
if __name__=='__main__':exercise()
