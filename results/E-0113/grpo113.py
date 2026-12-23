"""Grouped rollouts under a single frozen actor, and a length-normalized clipped policy update."""
from __future__ import annotations
import math
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
import scope113 as s
from navigator113 import batch, encode
from lessons113 import Ride

EPS = 1e-4


def advantages(values):
    r=np.asarray(values,dtype=np.float64)
    s.check(r.ndim==2 and r.shape[1]>1 and np.isfinite(r).all(),'reward array')
    return (r-r.mean(axis=1,keepdims=True))/(r.std(axis=1,keepdims=True)+EPS)


def objective(current,old,adv,w):
    delta=current-old
    # Clip log ratios only beyond the representable range, before exp.
    ratio=delta.clamp(-80,80).exp()
    base=ratio*adv
    bounded=ratio.clamp(.8,1.2)*adv
    return -(torch.minimum(base,bounded)*w).mean(), ((ratio<.8)|(ratio>1.2)).float().mean()


def public_policy(net, encodings, temp, width=256):
    """Read only public observations. One and the same policy for every member."""
    with torch.no_grad():
        out=[]
        for j in range(0,len(encodings),width):
            values=encodings[j:j+width]
            # Padding keeps the compute shape stable for tails. There is no batch-normalization.
            n=next(k for k in (1,8,32,64,128,256) if k>=len(values))
            tensors=batch(values+[values[0]]*(n-len(values)))
            p=net(*tensors)[:len(values)]
            out.append((p/temp).log_softmax(1))
        r=torch.cat(out).cpu().numpy()
    s.check(np.isfinite(r).all(), 'nonfinite prediction')
    return r


def collect(net, pairs, width, rng, temp):
    """No step cap other than the official one. No commands or states from the evaluator."""
    s.check(not net.training and temp>0 and width>=2 and len(pairs)>0,'collection mode')
    rides=[Ride(m,t)for m,t in pairs for _ in range(width)]
    paths=[[] for _ in rides]
    active=list(range(len(rides)))
    # This memoization cannot affect the next choice: it is keyed by the entire BlindView.
    cache={}
    while active:
        views=[rides[i].view() for i in active]
        missing=list(dict.fromkeys(v for v in views if v not in cache))
        if missing:
            inputs=list(map(encode,missing))
            logits=public_policy(net,inputs,temp)
            cache.update(zip(missing,zip(inputs,logits,strict=True),strict=True))
        known=[cache[v] for v in views]
        # i.i.d. Gumbel noises for independent categorical decisions, including repeated views.
        logits=np.stack([row[1] for row in known])
        choices=(logits+rng.gumbel(size=logits.shape)).argmax(1)
        following=[]
        for i,(x,l),a in zip(active,known,choices.tolist(),strict=True):
            paths[i].append((x,a,float(l[a])))
            if not rides[i].step(a):
                following.append(i)
        active=following
    records=[r.record()for r in rides]
    groups=[dict(task=t.record(),rides=records[j*width:(j+1)*width])
            for j,(_,t) in enumerate(pairs)]
    return paths,groups


def update(net,optim,paths,groups,temp,batch_size,epochs,shuffler):
    s.check(net.training and len(groups)>0,'update mode')
    returns=[[r['actual_return']for r in t['rides']]for t in groups]
    adv=advantages(returns)
    good=np.ptp(returns,axis=1)>0
    width=len(returns[0])
    s.check(len(paths)==len(groups)*width and all(len(path)==r['steps']
            for path,r in zip(paths,(r for t in groups for r in t['rides']),strict=True)),'paths')
    # Drop an entire flat group. Relative weight of every informative group is identical.
    active=[(t,float(a))for t,a,ok in zip(paths,adv.reshape(-1),np.repeat(good,width),strict=True)if ok]
    n=sum(len(t)for t,_ in active)
    stats=dict(updates=0,nonzero=0,informative=int(good.sum()),used=n,
               transitions=sum(map(len,paths)),loss=0.,clipped=0.,max_grad=0.)
    if not active:
        return stats
    rows=[(x,j,lp,ad,n/(len(active)*len(t)))for t,ad in active for x,j,lp in t]
    for epoch in range(epochs):
        shuffler.shuffle(rows)
        for begin in range(0,n,batch_size):
            part=rows[begin:begin+batch_size]
            values,commands,old,a,weights=zip(*part)
            inputs=batch(values)
            actions=torch.tensor(commands,device='cuda',dtype=torch.long)
            prev=torch.tensor(old,device='cuda',dtype=torch.float32)
            advs=torch.tensor(a,device='cuda',dtype=torch.float32)
            w=torch.tensor(weights,device='cuda',dtype=torch.float32)
            s.check(all(t.is_cuda for t in (*inputs,actions,prev,advs,w,*net.parameters())),'device')
            optim.zero_grad(set_to_none=True)
            logp=(net(*inputs)/temp).log_softmax(1)
            current=logp.gather(1,actions[:,None]).squeeze(1)
            if not epoch and not begin:
                error=(current-prev).abs().max().item()
                s.check(error<2e-4,'behavior policy does not match update')
                stats['initial_logp_error']=error
            loss,clipped=objective(current,prev,advs,w)
            s.check(loss.is_cuda,'loss device')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            if not stats['updates']:
                s.check(all(p.grad is not None and p.grad.is_cuda for p in net.parameters())
                        and all(t['exp_avg'].is_cuda and t['exp_avg_sq'].is_cuda
                                for t in optim.state.values()), 'gradient or Adam device')
            stats['updates']+=1
            stats['nonzero']+=int(norm.item()>0)
            stats['loss']+=loss.item()*len(part)
            stats['clipped']+=clipped.item()*len(part)
            stats['max_grad']=max(stats['max_grad'],norm.item())
    stats['loss']/=n*epochs
    stats['clipped']/=n*epochs
    return stats


def summary(records):
    s.check(records,'empty records')
    def quantile(k):
        return np.quantile([r[k]for r in records],(0,.25,.5,.75,.9,1)).tolist()
    counts=Counter(r['status']for r in records)
    sums={k:sum(r[k] for r in records)for k in
          ('steps','success','refuels','repairs','bumps','repeats','diagonal')}
    return dict(n=len(records),status=dict(counts),**sums,
                ret=math.fsum(r['actual_return']for r in records),rewards=quantile('actual_return'),
                winning_returns=sorted(set(round(r['actual_return'],3) for r in records if r['success'])),
                lengths=quantile('steps'),service_rides=sum(bool(r['services'])for r in records),
                service_wins=sum(int(bool(r['services'])and r['success'])for r in records))
