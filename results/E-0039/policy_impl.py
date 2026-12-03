"""Stateless eight-action policy; all neural route and turn parameters are trainable."""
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
R=ROOT/"results"
G=R/"E-0021/conditional/guarded"
sys.path[:0]=[str(ROOT),str(R/"E-0018")]
from policy import MOVES, OFFSETS, BlindView


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


route=module("p39_route",G/"route_base.py")
old_route=sys.modules.get("route_base")
try:
    sys.modules["route_base"]=route
    direction=module("p39_direction",G/"direction_base.py")
finally:
    if old_route is None:
        sys.modules.pop("route_base",None)
    else:
        sys.modules["route_base"]=old_route


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def tensors(values,device="cpu"):
    return tuple(torch.as_tensor(v,device=device) for v in values)


class Encoder:
    def __init__(self):
        self.routes=route.RouteEncoder()
        self.encode=lru_cache(maxsize=48)(self._encode)

    def _encode(self,v):
        if type(v) is not BlindView:
            raise TypeError("Expected the current E-0018 BlindView")
        x,p,ids=self.routes.encode(v)
        geom,prior,_,_=direction.task_geometry(v)
        legal=prior[0]>-999.
        px,py=v.position
        h,w=len(v.memory),len(v.memory[0])
        reveal=np.zeros(8,bool)
        for i in np.flatnonzero(legal):
            dx,dy=OFFSETS[i]
            nx,ny=px+dx,py+dy
            reveal[i]=any("?" in row[max(0,nx-1):min(w,nx+2)] for row in v.memory[max(0,ny-1):min(h,ny+2)])
        return x,p,ids,geom,legal,reveal


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.planner=route.Network()
        self.turn=nn.Sequential(nn.Linear(58,96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,1))
        self.gain=nn.Parameter(torch.tensor(.5))
        self.adjust=nn.Sequential(nn.Linear(58,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self,x,prior,ids,sites,legal,reveal,hard=False):
        """ids address a packed batch of all sites. Recompute the route on these weights."""
        scores=prior+self.planner.adjust(x).squeeze(-1)
        flat=scores.flatten(1).argmax(-1)
        row=torch.arange(len(x),device=x.device)
        kind=flat%3
        geom=sites[ids[row,flat//3,kind]]
        raw=scores[row,:,kind]
        base=(raw-raw.amax(-1,keepdim=True)).clamp_min(-4.).masked_fill(~legal,-1.e4)
        original=base.argmax(-1,keepdim=True)
        feasible=legal & (geom[:,:,7]>.5)
        default_feasible=feasible.gather(1,original)
        keep=feasible & (reveal | ~default_feasible)
        restore=default_feasible | ~keep.any(-1,keepdim=True)
        keep=keep | (torch.zeros_like(keep).scatter(1,original,restore) & legal)
        native=base+self.gain*self.turn(geom).squeeze(-1)
        outside=legal & ~keep
        gap=(native.masked_fill(~outside,-1.e4).amax(1)-native.masked_fill(~keep,-1.e4).amax(1)+2.5).clamp_min(0)
        logits=native-outside*gap[:,None]+self.adjust(geom).squeeze(-1)
        return logits.masked_fill(~(keep if hard else legal),-1.e4),keep


def initial():
    p=G.parent/"runs/G05-u12.pt"
    if sha(p)!="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980":
        raise ValueError("G05 weights differ")
    torch.manual_seed(3901)
    net=Network()
    loaded=net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"),strict=False)
    if set(loaded.missing_keys)!={f"adjust.{k}.{attr}" for k in (0,2) for attr in ("weight","bias")} or loaded.unexpected_keys:
        raise RuntimeError("Unexpected warm start")
    return net.eval()


def load_net(path):
    if path is None:
        return initial()
    net=Network()
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval()


def single(data):
    x,p,i,sites,legal,reveal=data
    return tensors((x[None],p[None],i[None],sites,legal[None],reveal[None]))


class Actor:
    def __init__(self,net,hard=False):
        self.encoder=Encoder()
        self.net=net.cpu().eval()
        self.hard=hard

    @torch.inference_mode()
    def __call__(self,view):
        logits,_=self.net(*single(self.encoder.encode(view)),hard=self.hard)
        return MOVES[int(logits[0].argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    return Actor(load_net(weights_path))
