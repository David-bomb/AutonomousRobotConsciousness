import math
import time
import numpy as np
import torch
from torch import nn
from common import GAMMA,LAMBDA,LIMIT,TEMP,tensors


class Critic(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(10,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))


def gae(rewards,values):
    last_adv,next_value=0.,0.
    adv=np.zeros_like(rewards)
    for j in reversed(range(len(rewards))):
        last_adv=float(rewards[j])+GAMMA*next_value-float(values[j])+GAMMA*LAMBDA*last_adv
        adv[j]=last_adv
        next_value=float(values[j])
    return adv,adv+values


def pack(blocks_by_map):
    """Pack every address of every retained view, with disjoint indices on the GPU."""
    xs,priors,targets,sites,legal,reveal=([] for _ in range(6))
    count=0
    for x,p,ids,features,allowed,opened in blocks_by_map:
        n,s=features.shape[:2]
        if ids.min()<0 or ids.max()>=s:
            raise ValueError("Invalid address in an observation")
        targets.append(ids+(count+np.arange(n)*s)[:,None,None])
        sites.append(features.reshape(n*s,8,58))
        count+=n*s
        xs.append(x)
        priors.append(p)
        legal.append(allowed)
        reveal.append(opened)
    return tuple(np.concatenate(items) for items in (xs,priors,targets,sites,legal,reveal))


def minibatch(data,idx):
    x,p,ids,sites,legal,reveal=data
    return x[idx],p[idx],ids[idx],sites,legal[idx],reveal[idx]


@torch.no_grad()
def dataset(results,critic):
    packed=pack([bundle[1] for _,bundle in results])
    data=tensors(packed,"cuda")
    values=[]
    for rec,(idx,blocks,priv,old,rewards,oldp) in results:
        v=critic(torch.from_numpy(priv).cuda()).squeeze(-1).cpu().numpy()
        adv,target=gae(rewards,v)
        actions=np.frombuffer(rec["moves"].encode(),np.uint8).astype(np.int64)-48
        weight=len(actions)/len(idx)
        values.append((priv[idx],actions[idx],old[idx],adv[idx],target[idx],np.full(len(idx),weight,np.float32),oldp))
    aux=tensors([np.concatenate(v) for v in zip(*values)],"cuda")
    priv,actions,old,adv,target,w,oldp=aux
    avg=(adv*w).sum()/w.sum()
    var=((adv-avg).square()*w).sum()/w.sum()
    if abs(float(w.sum())-sum(r["steps"] for r,_ in results))>.01:
        raise ValueError("Thinned step weights do not reconstruct the total")
    norm=(adv-avg)/(var+1.e-8).sqrt()
    return data,(priv,actions,old,norm,target,w/w.mean(),oldp)


def update(actor,critic,optimizer,results,rng,pilot):
    data,aux=dataset(results,critic)
    priv,actions,old,adv,target,w,oldp=aux
    count=len(actions)
    device=actions.device
    panel=torch.arange(min(128,count),device=device)
    names=("planner.adjust.0.weight","turn.0.weight","turn.4.weight","adjust.2.weight")
    named=dict(actor.named_parameters())
    starts={name:named[name].detach().clone() for name in names}
    with torch.no_grad():
        initial_logits=actor(*minibatch(data,panel))[0]
        p0=(initial_logits/TEMP).softmax(-1)
        max_p=max_lp=0.
        for i in range(0,count,256):
            ids=torch.arange(i,min(i+256,count),device=device)
            lp=(actor(*minibatch(data,ids))[0]/TEMP).log_softmax(-1)
            picked=lp.gather(1,actions[ids,None]).squeeze(1)
            max_lp=max(max_lp,float((picked-old[ids]).abs().max()))
            max_p=max(max_p,float((lp.exp()-oldp[ids]).abs().max()))
        if pilot and (max_p>5e-5 or max_lp>3e-4):
            raise ValueError(f"Unchanged CPU/GPU distributions differ: {max_p}, {max_lp}")
    stats=np.zeros(4,np.float64)
    gradients={}
    total=0
    for epoch in range(4):
        perm=rng.permutation(count)
        for start in range(0,count,256):
            batch=torch.as_tensor(perm[start:start+256],device=device)
            logits=actor(*minibatch(data,batch))[0]
            lp=(logits/TEMP).log_softmax(-1)
            logratio=lp.gather(1,actions[batch,None]).squeeze(1)-old[batch]
            ratio=logratio.exp()
            pg=-torch.minimum(ratio*adv[batch],ratio.clamp(.85,1.15)*adv[batch])
            ent=-(lp.exp()*lp).sum(-1)
            value=(critic(priv[batch]).squeeze(-1)-target[batch]).square()
            loss_policy=(w[batch]*pg).mean()
            if pilot and not gradients:
                gg=torch.autograd.grad(loss_policy,[named[k] for k in names],retain_graph=True)
                gradients={k:float(v.norm()) for k,v in zip(names,gg)}
            loss=loss_policy+(w[batch]*(.5*value-.003*ent)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()),.8,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kld=(ratio-1-logratio)
                numbers=torch.stack([(w[batch]*v).sum() for v in (kld,(ratio.sub(1).abs()>.15).float(),ent,value)])
                stats+=numbers.cpu().numpy()
                total+=len(batch)
    with torch.no_grad():
        now=actor(*minibatch(data,panel))[0]
        delta=((now/TEMP).softmax(-1)-p0).abs().amax(-1)
        change={k:float((named[k]-starts[k]).norm()) for k in names}
    if pilot and (min(gradients[k] for k in names[:3])<=0 or min(change[k] for k in names[:3])<=0 or not (delta>1e-7).any()):
        raise RuntimeError(f"No observable full-network PPO update: {change}, {gradients}")
    reserved=torch.cuda.max_memory_reserved()
    if reserved>LIMIT:
        raise RuntimeError(f"CUDA memory limit exceeded: {reserved}")
    kl,clip,entropy,vloss=stats/total
    return dict(n=count,steps=sum(r["steps"] for r,_ in results),changed_prob=int((delta>1e-7).sum()),
        changed_actions=int((now.argmax(-1)!=initial_logits.argmax(-1)).sum()),panel=len(panel),
        max_p_delta=float(delta.max()),cpu_gpu_prob=max_p,cpu_gpu_logp=max_lp,weights_delta=change,
        pure_ppo_grad=gradients,kl=float(kl),clip_fraction=float(clip),entropy=float(entropy),
        value_mse=float(vloss),reserved=reserved,allocated=torch.cuda.max_memory_allocated())
