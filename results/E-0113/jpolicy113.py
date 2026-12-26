"""J: a learned first decision and a fixed continuation. All observations are BlindView."""
from __future__ import annotations
import io
import math
import os
import sys
from pathlib import Path

import scope113 as s

# Deny archived inputs before importing any loaders. Only a pinned post-training
# comparison may opt in, and only from the report or fixed-action replay process.
REFERENCE=s.HERE/'design/j-reference'
_reference_open=False


def refuse(event,args):
    if event not in ('open','os.listdir','os.scandir','os.rename','os.remove','os.mkdir','os.rmdir','os.truncate'):
        return
    for x in args[:2] if event=='os.rename' else args[:1]:
        if not isinstance(x,(str,bytes)):
            continue
        p=Path(os.path.abspath(os.fsdecode(x)))
        if p.is_relative_to(REFERENCE):
            if not (_reference_open and s.ROLE in ('replay','report') and event=='open'
                    and not (args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
                    and p in {REFERENCE/k for k in ('rn49-dev.json','manifest.json','seal.json')}):
                raise PermissionError('historical dev blocked')
        if p.is_relative_to(s.HERE/'archives') and not (
                p in {ARCHIVE/k for k in ('manifest.json','seal.json',*FILES)} and
                event=='open' and not(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))):
            raise PermissionError('archive allowlist')


sys.addaudithook(refuse)

import session113 as st
import corpus113 as data
import torch
import numpy as np
from torch import nn
from policy import BlindView
from lessons113 import Ride, MOVES

ARCHIVE=s.HERE/'archives/J-before-01'
SEAL='2222e3fb90a22bf78ee097be344ca460a241977728f3c09c313c784c9d945bd5'
MANIFEST='b06fd478e14053e45e0695b06bccd8084778fbcf0f42b1bc38c5f41ab5a41275'
FILES={'policy_impl.py':'ebe3cb3cd3cc9a8a57e2178d958bb7c1018555d0fbabd9a455ffe079a5750832',
       'RN49-weights.pt':'ec478d3d4923e1b2f0175e7acb3e3595caa14b28f3b238ad127444dea9f7faee',
       'U46-weights.pt':'01e1df9a8659bf38841e9d84deb553d8d445ce3e7cc1595004fcf1a3d1ee973d'}
DIGEST={'RN49':'faad6b539c5f0d703fa05f7eaa069b00e9a4a19113e5359e8447f42b4d2d0adc',
        'U46':'3d23bb6b30a260c8c50957a27190898f531a37083c264be86d09852e63d56b37'}
WIDTH=32
N_MOVES=8
EAST=1
WEST=3
RIDGE=.1
TEMP=.80
SEED=11309
LR=2.5e-5
QUEUE='ccc0ccba2b8d94263b27886f618ad844d85bdc6b73f2e63309cb6fadeb32e953'
ARMS=('plain','transfer')


def archive():
    s.check(s.digest(s.native(ARCHIVE/'seal.json'))==SEAL and
            s.digest(s.native(ARCHIVE/'manifest.json'))==MANIFEST==s.read(ARCHIVE/'seal.json')['manifest'],'archive')
    m=s.read(ARCHIVE/'manifest.json')
    s.check(set(m['inputs'])==set(FILES) and all(m['files'][p]['sha']==h==s.digest(s.native(ARCHIVE/p))
                                                for p,h in FILES.items()),'archive contents')
    s.check(s.pack([(v.name,v.value)for v in MOVES])==s.pack([["NORTH",[0,-1]],["EAST",[1,0]],["SOUTH",[0,1]],["WEST",[-1,0]],["NE",[1,-1]],["SE",[1,1]],["SW",[-1,1]],["NW",[-1,-1]]]),'move order')
    return m


def guard_hook(run,check):
    """During learning, prohibit even saved evaluations, unrelated weights and other runs."""
    s.check(run.parent==s.HERE/'runs','run path')
    permitted={data.SPLIT,check,check.parent/'registration.json',s.HERE/'confirm/probe-j-one--probe-j-two.json',ARCHIVE/'manifest.json',ARCHIVE/'seal.json',*(ARCHIVE/p for p in FILES)}
    def hook(event,args):
        if event not in ('open','os.listdir','os.scandir','os.rename','os.remove','os.mkdir','os.rmdir','os.truncate'):
            return
        write=(event not in ('open','os.listdir','os.scandir') or
               (event=='open' and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
        for x in args[:2] if event=='os.rename' else args[:1]:
            if not isinstance(x,(str,bytes)):
                continue
            p=Path(os.path.abspath(os.fsdecode(x)))
            if not p.is_relative_to(s.HERE):
                continue
            if p.is_relative_to(run) and not(write and p==run/'registration.json'):
                continue
            if not write and (p in permitted or p==s.HERE or p.parent==s.HERE and p.suffix=='.py'
                            or p.parent==s.HERE/'__pycache__' and p.suffix=='.pyc'):
                continue
            raise PermissionError((event,str(p)))
    return hook


def guard(run,check):
    s.check(s.ROLE=='train','training guard')
    hook=guard_hook(run,check)
    sys.addaudithook(hook)


def legacy():
    # Read only the pinned source. Ignore the import cache even if present.
    p=s.native(ARCHIVE/'policy_impl.py')
    raw=p.read_bytes()
    s.check(s.sha(raw)==FILES['policy_impl.py'],'historical encoder')
    import types
    obj=types.ModuleType('j_policy_impl')
    exec(compile(raw,str(p),'exec'),obj.__dict__)
    s.check(obj.MOVES==MOVES and obj.SIDE==64,'interface')
    return obj


def parent(api,name,device='cuda'):
    s.check(name in DIGEST,'origin')
    f=name+'-weights.pt'
    raw=s.native(ARCHIVE/f).read_bytes()
    s.check(s.sha(raw)==FILES[f],'parent file')
    v=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    s.check(v['encoder']=='cnn' and st.tensors_digest(v['state'])==DIGEST[name],'logical parent')
    net=api.Navigator('cnn')
    net.load_state_dict(v['state'],strict=True)
    net=net.to(device).eval().requires_grad_(False)
    s.check(st.tensors_digest(net.state_dict())==DIGEST[name]and
            sum(v.numel()for v in net.parameters())==93152,'parent')
    return net


class Start(nn.Sequential):
    """The two extra terms vanish after any first attempt, including a wall hit."""
    def __init__(self,head,coef):
        super().__init__(*head)
        self.register_buffer('beta',coef.detach().clone())
        self.shift=nn.Parameter(coef.new_zeros(128))
        self.register_buffer('axis',coef.new_tensor([0,1,0,-1,0,0,0,0]),persistent=False)

    def forward(self,x):
        first=x[:,623:624]==1.
        u=self[0](x)
        z=self[2](self[1](torch.where(first,u+self.shift,u)))
        delta=torch.relu((x[:,544:615]*self.beta).sum(1,keepdim=True))
        return torch.where(first,z+delta*self.axis,z)


def add_head(net,coef):
    s.check(coef.shape==(71,) and coef.dtype==torch.float32 and torch.isfinite(coef).all().item(),'coefficients')
    net.head=Start(net.head,coef)
    net.eval()
    s.check([n for n,w in net.named_parameters()if w.requires_grad]==['head.shift'],'trainable terms')
    return net


def invariant(model,coef=None):
    raw={k:v for k,v in model.state_dict().items() if k not in ('head.shift','head.beta')}
    s.check(st.tensors_digest(raw)==DIGEST['RN49'] and model.head.shift.shape==(128,)
            and (coef is None or torch.equal(coef,model.head.beta))
            and all(torch.isfinite(x).all().item()for x in model.state_dict().values()),'changed parent or invalid')


def batch(api,views):
    s.check(0<len(views)<=WIDTH and all(type(v)is BlindView for v in views),'public batch')
    items=[api.encode(v)for v in views]
    return api.batch(items+[items[0]]*(WIDTH-len(items)),device='cuda')


@torch.no_grad()
def predict(api,net,views):
    rows=[]
    for j in range(0,len(views),WIDTH):
        sub=views[j:j+WIDTH]
        pred=net(*batch(api,sub))[:len(sub)]
        s.check(pred.shape==(len(sub),8) and bool(pred.is_cuda),'logits')
        rows.extend(pred.cpu().numpy())
    s.check(not rows or bool(np.isfinite(rows).all()),'nonfinite scores')
    return rows


def fit(x,y):
    s.check(x.is_cuda and y.is_cuda and x.shape==(len(y),71)and y.shape[1]==8,'ridge input')
    a=x.double()
    b=(y-y.mean(1,keepdim=True)).double()
    mat=a.T@a+RIDGE*torch.eye(71,device=a.device,dtype=a.dtype)
    rhs=a.T@b
    beta=torch.linalg.solve(mat,rhs)
    error=float((mat@beta-rhs).abs().max())
    s.check(torch.isfinite(beta).all().item()and error<1e-7,'linear system')
    coef=beta.float()
    return (coef[:,EAST]-coef[:,WEST])*.5,coef,error


@torch.no_grad()
def projection(api,old,teacher,starts):
    s.check(len(starts)==900 and all(v.last_move is None for v in starts),'all training starts')
    xs=[];target=[];initial=[]
    for j in range(0,len(starts),WIDTH):
        sub=starts[j:j+WIDTH];n=len(sub)
        tensors=batch(api,sub)
        base=old(*tensors)[:n]
        xs.append(tensors[-1][:n,:71])
        target.append(teacher(*tensors)[:n]-base)
        initial.append(base)
    x=torch.cat(xs)
    y=torch.cat(target)
    s.check(x.abs().max().item()<=1. and y.abs().max().item()>0,'ridge domain')
    beta,full,err=fit(x,y)
    z=torch.cat(initial)
    return beta,dict(x=x,y=y,full=full,residual=err,old=z)


def noise(seed,ordinal):
    gen=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,ordinal,1130901])))
    return gen.gumbel(size=(4,8))


@torch.no_grad()
def simulate(api,net,base,items,seed,offset):
    """Only the first decision is stochastic. Cache exact duplicate views in this wave."""
    n=len(items)
    s.check(0<n<=16,'width')
    episodes=[Ride(m,t)for m,t in items for _ in range(4)]
    starts=[ep.view() for ep in episodes[::4]]
    x=batch(api,starts)
    lp=(net(*x)[:n]/TEMP).log_softmax(-1)
    s.check(tuple(lp.shape)==(n,8) and torch.isfinite(lp).all().item()and
            (lp.exp().sum(1)-1.).abs().max().item()<2e-6,'invalid sampling logits')
    rnd=np.stack([noise(seed,j)for j in range(offset,offset+n)])
    sampled=(lp.cpu().numpy()[:,None,:]+rnd).argmax(2)
    active=[k for k,r in enumerate(episodes) if not r.step(int(sampled[k//4,k%4]))]
    cache={}
    while active:
        views=[episodes[i].view() for i in active]
        new=list(dict.fromkeys(v for v in views if v not in cache))
        s.check(all(v.last_move is not None for v in new),'later action')
        if new:
            pred=predict(api,net,new)
            actual=predict(api,base,new)
            s.check(np.array_equal(pred,actual),'post-start mismatch')
            cache.update((v,int(z.argmax()))for v,z in zip(new,pred,strict=True))
        active=[i for i,v in zip(active,views,strict=True) if not episodes[i].step(cache[v])]
    paths=[r.record()for r in episodes]
    return x,lp,sampled,paths,len(cache),st.tensors_digest(torch.from_numpy(rnd))

def update(net,optim,x,logp,sample,paths):
    from grpo113 import advantages,objective
    n=len(sample)
    rewards=np.array([z['actual_return']for z in paths],np.float64).reshape(n,4)
    normalized=advantages(rewards)
    adv=logp.new_tensor(normalized)
    actions=torch.as_tensor(sample,dtype=torch.long,device='cuda')
    old=logp.gather(1,actions).detach()
    norms=[];changes=[];losses=[];clipped=[];distance=[]
    for epoch in range(2):
        before=net.head.shift.detach().clone()
        q=(net(*x)[:n]/TEMP).log_softmax(-1)
        s.check(torch.isfinite(q).all().item() and (q.exp().sum(1)-1.).abs().max().item()<2.e-6,
                'invalid update logits')
        current=q.gather(1,actions)
        distance.append(float((current.detach()-old).abs().max()))
        s.check((epoch!=0 or torch.equal(current.detach(),old)) and distance[-1]<80,'inconsistent or unstable probabilities')
        # Every group and every first action has the same weight, including flat groups.
        loss,frac=objective(current,old,adv,torch.ones_like(adv))
        s.check(loss.is_cuda and torch.isfinite(loss).item(),'loss')
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad=net.head.shift.grad
        s.check(grad is not None and grad.is_cuda and not any(v.grad is not None for v in net.parameters()
                                                               if v is not net.head.shift),'gradient isolation')
        norms.append(float(torch.nn.utils.clip_grad_norm_([net.head.shift],1.,error_if_nonfinite=True)))
        optim.step()
        changes.append(int((net.head.shift!=before).sum()))
        losses.append(loss.item());clipped.append(frac.item())
    return dict(informative=int((np.ptp(rewards,axis=1)>0).sum()),mixed=int((((rewards>0).sum(1)>0)&
                ((rewards>0).sum(1)<4)).sum()),norms=norms,changes=changes,loss=losses,clipped=clipped,
                log_gaps=distance,sample=sample.tolist(),logp=logp.detach().cpu().tolist())


def adam(net):
    return torch.optim.Adam([net.head.shift],lr=LR,foreach=False,fused=False)


def lessons():
    import random
    from lessons113 import Map
    rows=data.bank('learn')
    by={}
    for r in rows:
        by.setdefault(r['family'],[]).append(r['name'])
    keys=sorted(by)
    rng=random.Random(11308)
    for fam in keys:
        rng.shuffle(by[fam])
    plan=[(k,by[k][j])for j in range(90)for k in rng.sample(keys,len(keys))]
    s.check(len(plan)==len({p[1]for p in plan})==900 and st.key(plan)==QUEUE,'order')
    db={r['name']:r for r in rows}
    maps=[Map(db[k])for _,k in plan]
    return [(m,m.task())for m in maps]


def init(api,items,arm):
    s.check(arm in ARMS,'arm')
    old=parent(api,'RN49');teacher=parent(api,'U46')
    starts=[Ride(m,t).view()for m,t in items]
    coeff,panel=projection(api,old,teacher,starts)
    actual=coeff if arm=='transfer' else torch.zeros_like(coeff)
    net=add_head(parent(api,'RN49'),actual)
    warm=torch.as_tensor(np.stack(predict(api,net,starts)),device='cuda')
    delta=torch.relu((panel['x']*actual).sum(1))
    s.check(torch.equal(warm,panel['old']+delta[:,None]*net.head.axis),'first-action mismatch')
    panel.update(applied=actual,projected=coeff,warm=warm)
    return net,old,starts,panel
