"""Memoryless G05 and a conditional weighted-tree proposal."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT),str(HERE.parent/"E-0018")]
from tree import Belief,Conductance,layout,module
from policy import MOVES,BlindView

G=HERE.parent/"E-0021/conditional/guarded"
old={n:sys.modules.get(n) for n in ("direction_base","route_base")}
try:
    sys.modules["route_base"]=module("mt65_route",G/"route_base.py")
    sys.modules["direction_base"]=module("mt65_direction",G/"direction_base.py")
    guarded=module("mt65_guard",G/"policy_impl.py")
finally:
    for k,m in old.items():
        if m is None: sys.modules.pop(k,None)
        else: sys.modules[k]=m


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.tree=Conductance()
        self.guard=guarded.PhysicalNet().requires_grad_(False)
        self.head=nn.Sequential(nn.Linear(12,24),nn.Tanh(),nn.Linear(24,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,ctx,prior,actions):
        correction=3*self.head(ctx).squeeze(-1).tanh()
        scores=torch.stack((torch.zeros_like(prior),prior+correction),dim=-1)
        indices=torch.arange(8,device=ctx.device)
        return torch.where(actions.unsqueeze(-1)==indices,scores.unsqueeze(-1),-10000.).amax(-2)


def initial():
    torch.manual_seed(6502)
    net=Network()
    path=G.parent/"runs/G05-u12.pt"
    if sha(path)!="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980":
        raise ValueError("G05 weights changed")
    net.guard.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval()


def load_net(path):
    net=Network()
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval()


class Policy:
    def __init__(self,net,mode="S"):
        self.net=net
        self.mode=mode
        self.guard=guarded.GuardedPolicy(net.guard)
        self.world=lru_cache(maxsize=3)(self._world)
        self.encode=lru_cache(maxsize=128)(self._encode)

    def _world(self,memory,goal):
        f,reason=layout(memory,goal)
        return (None if f is None else Belief(f,self.net.tree,self.mode in ("U","US"))),reason

    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView: raise TypeError("expected BlindView")
        x,b,_,target=self.guard.inputs(v)
        default=int(self.net.guard(torch.from_numpy(x),torch.from_numpy(b)).argmax())
        ctx=np.zeros(12,np.float32)
        actions=np.array([default,default],np.int64)
        fallback=(ctx,np.float32(-10000),actions)
        if self.mode=="off":return (*fallback,"off",0)
        px,py=v.position; w=len(v.memory[0]); pos=py*w+px
        goal=(py+v.dy)*w+px+v.dx
        world,reason=self.world(v.memory,goal)
        if world is None: return (*fallback,reason,0)
        fused=self.mode in ("S","US")
        answer=world.mass(pos,target,(v.fuel_distance,v.repair_distance),fused)
        if answer is None:return (*fallback,"no_path",0)
        mass,inside,matches=answer
        a=int(mass.argmax())
        dx,dy=MOVES[a].value
        if v.window[1+dy][1+dx]=="#":return (*fallback,"wall",0)
        f=world.f
        ty,tx=divmod(target,w)
        kind="B" if target==goal else v.memory[ty][tx]
        ctx[:]=[kind=="B",kind=="F",kind=="R",mass[a],np.sort(mass)[-2],inside,np.log1p(f.ncomp)/7,
                min(f.evidence/60,2),f.hypothesized.mean(),a==default,
                abs(tx-px)/w,abs(ty-py)/len(v.memory)]
        actions[1]=a
        return ctx,np.float32(2 if inside else np.log(max(mass[a],1e-8)/.50)),actions,("fixed" if inside else "exit"),matches

    @torch.no_grad()
    def __call__(self,v):
        ctx,p,a,_,_=self.encode(v)
        return MOVES[int(self.net(torch.from_numpy(ctx),torch.as_tensor(p),torch.from_numpy(a)).argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    return Policy(load_net(weights_path),"S")
