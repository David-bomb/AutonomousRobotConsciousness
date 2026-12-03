"""Use two real readings to reweight common quantile ranks of frontier distances."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn
from guard_base import GuardedPolicy, PhysicalNet
from policy import MOVES, OFFSETS, BlindView


ROOT=Path(__file__).resolve().parents[2]
SNAP=ROOT/"results/E-0035/policy_impl.py"
if hashlib.sha256(SNAP.read_bytes()).hexdigest()!="931b90a68d0cda9b499635458ef9331c2a929c5f3fd0af271ce95b41d8ca4505":
    raise ValueError("unapproved snapshot feature implementation")
spec=importlib.util.spec_from_file_location("e46_snapshot_features",SNAP)
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
RANKS=(.1,.3,.5,.7,.9)


class Quantiles(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(180,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,5))
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():self.net[-1].bias.copy_(torch.tensor([-.6,-.25,0.,.4,.9]))

    def forward(self,pair):
        low,typical,upper=pair[...,:3].unbind(-1)
        shift=self.net(pair[...,3:]).clamp(-2.5,2.5).sort(-1).values
        estimate=(1+typical.unsqueeze(-1))*shift.exp()-1
        return torch.minimum(upper.unsqueeze(-1),torch.maximum(low.unsqueeze(-1),estimate))


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard=PhysicalNet().requires_grad_(False)
        self.quantiles=Quantiles()
        self.select=nn.Sequential(nn.Linear(10,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.select[-1].weight);nn.init.zeros_(self.select[-1].bias)

    def forward(self,ctx,prior,actions):
        delta=3*self.select(ctx).tanh()
        logits=prior+torch.cat([torch.zeros_like(delta),delta],-1)
        return torch.where(actions.unsqueeze(-1)==torch.arange(8,device=ctx.device),
                           logits.unsqueeze(-1),-10000.).amax(-2)


class Field:
    def __init__(self,b,net):
        self.snapshot=s=previous.Snapshot(b)
        ns=len(s.front);nt=len(s.targets)
        pairs=np.empty((ns,nt,183),np.float32)
        pairs[...,:84]=s.geom[:ns]
        pairs[...,84:124]=s.emb[s.front,None,:]
        pairs[...,124:164]=s.emb[s.targets][None,:,:]
        pairs[...,164:180]=s.pool.numpy()[0]
        pairs[...,180:]=np.eye(3)[s.kinds][None,:,:]
        pairs[np.equal(s.front[:,None],s.targets[None,:]),:3]=0.
        with torch.no_grad():
            self.cost=net(torch.from_numpy(pairs)).numpy()
        if (pairs[...,0]>=10000).any():
            from scipy.sparse.csgraph import connected_components
            _,labels=connected_components(previous.known_graph((b==1)|(b>=3)),directed=False)
            self.cost[labels[s.front,None]!=labels[s.targets][None,:]]=previous.INF

    def all_lengths(self,p):
        s=self.snapshot;nf=len(s.front)
        direct=s.dist[nf:,p,None]
        if not nf:return np.broadcast_to(direct,(len(s.targets),5)).copy()
        return np.minimum(direct,(s.dist[:nf,p,None,None]+self.cost).min(0))

    def posterior(self,p,readings,condition):
        s=self.snapshot
        predicted=self.all_lengths(p)
        logweights=np.zeros(5)
        if condition:
            for k,real in enumerate(readings,1):
                group=s.kinds==k
                if real is not None and real>=0 and group.any():
                    model=predicted[group].min(0)
                    if np.all(model>=previous.INF/2):
                        return None,predicted
                    logweights-=np.abs(model-real)/(1+.12*real)
                elif real is not None and real>=0:
                    return None,predicted
        weights=np.exp(logweights-logweights.max())
        return weights/weights.sum(),predicted

    def action_cost(self,k,positions,w):
        s=self.snapshot;nf=len(s.front)
        direct=s.dist[nf+k,positions]
        if nf:
            pr=s.dist[:nf,positions].T
            separate=np.minimum(direct[:,None],(pr[:,:,None]+self.cost[None,:,k,:]).min(1))
        else:
            separate=np.broadcast_to(direct[:,None],(len(positions),5))
        return separate@w,separate


def supported_action(base,ids,average,ranked,weights):
    if average[0]>=previous.INF/2:return None
    best=average[1:].min()
    winners=ids[average[1:]<=best+1e-5]
    action=int(base if base in winners else winners[0])
    index=int(np.flatnonzero(ids==action)[0])+1
    shortest=(ranked[index]<=ranked[1:].min(0)+1e-5)&(ranked[index]<=ranked[0]-1+1e-4)
    support=float(weights@shortest)
    return (action,support) if support>=.70 else None


class Encoder:
    def __init__(self,net,mode="condition"):
        self.net=net;self.mode=mode;self.guard=GuardedPolicy(net.guard)
        self.field=lru_cache(maxsize=3)(self._field)
        self.encode=lru_cache(maxsize=256)(self._encode)

    def _field(self,memory,goal):
        return Field(previous.spatial.board(memory,goal),self.net.quantiles)

    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        x,old,_,target=self.guard.inputs(v)
        base=int(self.net.guard(torch.from_numpy(x),torch.from_numpy(old)).argmax())
        actions=np.array([base,base],np.int64);prior=np.array([0.,-10000.],np.float32);ctx=np.zeros(10,np.float32)
        if self.mode=="off":return ctx,prior,actions
        px,py=v.position;w=len(v.memory[0]);p=py*w+px
        field=self.field(v.memory,(px+v.dx,py+v.dy))
        s=field.snapshot
        k=int(np.flatnonzero(s.targets==target)[0])
        ids=np.array([i for i,(dx,dy) in enumerate(OFFSETS)
                      if "#" not in (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1])])
        if len(ids)<2:return ctx,prior,actions
        pos=np.r_[p,p+OFFSETS[ids,0]+w*OFFSETS[ids,1]]
        weights,_=field.posterior(p,(v.fuel_distance,v.repair_distance),self.mode!="uniform")
        if weights is None:return ctx,prior,actions
        average,ranked=field.action_cost(k,pos,weights)
        candidate=supported_action(base,ids,average,ranked,weights)
        if candidate is None:return ctx,prior,actions
        a,support=candidate
        prior[1]=1.;actions[1]=a
        kind=s.kinds[k]
        ctx[:]=[kind==0,kind==1,kind==2,support,weights.max(),weights@np.linspace(0,1,5),len(ids)/8,
                v.fuel_distance is not None,v.repair_distance is not None,min(3.,average[0]/35)]
        return ctx,prior,actions


class Policy:
    def __init__(self,net):self.net=net;self.encoder=Encoder(net)
    @torch.no_grad()
    def __call__(self,v):return MOVES[int(self.net(*(torch.from_numpy(a) for a in self.encoder.encode(v))).argmax())]


def load_policy(weights_path):
    net=Network()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
