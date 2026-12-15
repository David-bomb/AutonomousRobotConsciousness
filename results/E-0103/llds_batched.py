"""Воспроизводимый ноль LLDS на старой политике. Меняется только вычисление штрафа."""
import copy
from types import SimpleNamespace
import torch
import protocol  # Configure paths to the archived training runtime.
import objectives

def loss(current,old,reference,advantage,weight,preserve_scale):
    # The policy ratio always uses the probability recorded at sampling.
    # Both terms of the hinge now use the same batch shape and order.
    primary,clipped=objectives.token_loss("grpo",current,old,advantage,weight,preserve_scale)
    guard=(advantage>=0)*(reference.detach()-current).relu()
    return primary+.2*preserve_scale*guard.mean(),clipped

def fit(learner,paths,adv,method):
    if method!="llds":
        return objectives.fit(learner,paths,adv,method)
    frozen=SimpleNamespace(net=copy.deepcopy(learner.net).requires_grad_(False))
    assert not any(isinstance(v,(torch.nn.Dropout,torch.nn.modules.batchnorm._BatchNorm)) for v in frozen.net.modules())
    count=sum(map(len,paths))
    kept=sum(len(p) for p,a in zip(paths,adv,strict=True) if a>=0)
    rows=[]
    for path,a in zip(paths,adv,strict=True):
        weight=count/(len(paths)*len(path))
        rows.extend((*row,a,weight) for row in path)
    stats=[]
    for _ in range(2):
        learner.rng.shuffle(rows)
        for pos in range(0,len(rows),learner.cfg["batch"]):
            part=rows[pos:pos+learner.cfg["batch"]]
            cur,old=objectives.logps(learner,part)
            with torch.no_grad():same,_=objectives.logps(frozen,part)
            if not stats:assert torch.equal(cur,same)
            a,w=cur.new_tensor([r[3:] for r in part]).T
            value,fraction=loss(cur,old,same,a,w,count/max(1,kept))
            learner.optim.zero_grad(set_to_none=True)
            value.backward()
            stats.append((float(value.detach()),float(fraction),objectives.update(learner)))
    return stats

def check():
    gen=torch.Generator().manual_seed(95002)
    p=torch.randn(96,dtype=torch.float64,generator=gen,requires_grad=True)
    ref=torch.randn(96,dtype=torch.float64,generator=gen)
    a=torch.tensor([-1.,0.,1.]*32,dtype=torch.float64)
    w=torch.rand(96,generator=gen,dtype=torch.float64)
    base,c=objectives.token_loss("llds",p,ref,a,w,1.5)
    new,d=loss(p,ref,ref,a,w,1.5)
    assert torch.equal(base,new) and torch.equal(c,d)
    assert torch.equal(torch.autograd.grad(base,p)[0],torch.autograd.grad(new,p)[0])
    assert torch.autograd.gradcheck(lambda v:loss(v,ref,ref,a,w,1.5)[0],(p,))
    altered=p.detach()+1.e-6
    zeros=torch.zeros_like(p)
    exact=loss(p,altered,p.detach(),zeros,w,1.)[0]
    assert exact==0 and torch.equal(torch.autograd.grad(exact,p)[0],zeros)
    a2=torch.ones_like(p)
    primary=objectives.token_loss("grpo",p,altered,a2,w,1.)[0]
    actual=loss(p,altered,p.detach(),a2,w,1.)[0]
    assert torch.equal(primary,actual) and torch.equal(torch.autograd.grad(primary,p)[0],torch.autograd.grad(actual,p)[0])
    return dict(loss=True,gradient=True,gradcheck=True,rollout_ratio=True,zero_at_reference=True)
