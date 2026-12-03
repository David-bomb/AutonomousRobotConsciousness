"""A stateless selector of fixed navigation policies, evaluated on one BlindView."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "results"
sys.path[:0] = [str(ROOT),str(R/"E-0018")]
from policy import MOVES, OFFSETS, BlindView

WEIGHTS = {
    "I": (R/"E-0020/itinerary/runs/I02/frozen.pt","2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"),
    "H": (R/"E-0021/barriers/runs/H01/imitation.pt","d8f790f6782abf22b5a711711a8142343f75bf5d8f068ada000999e2739a290c"),
    "L": (R/"E-0024/runs/L02/frozen.pt","507043cec4a4ec466222f34d7ff66ef6c0463eb97e9c2793c61ccf80bb917475"),
    "C": (R/"E-0020/completion/runs/before.pt","9e03993887f03048fcb7e6267e7be2e5ddd8cc8e96c477003da4abfeb67be41b"),
    "G": (R/"E-0021/gating/runs/H11-r1/teacher.pt","05b2c8d2fd6ebf51b390eb74c21ffdbc4bd4584b4969ece4865cdc41a5485194")}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    return instance


import_paths = list(sys.path)
try:
    g = module("e26_family", R/"E-0021/gating/policy_impl.py")
finally:
    sys.path[:] = import_paths
h = g.h
i = h.itinerary
c = module("e26_completion",R/"E-0020/completion/policy_impl.py")
# L02 uses a target-index version of its geometrical encoder. Bind that exact
# dependency at import time, regardless of earlier policies in the same worker.
previous_route = sys.modules.get("route_base")
try:
    sys.modules["route_base"] = module("e26_corridor_route",R/"E-0024/route_base.py")
    l = module("e26_corridor",R/"E-0024/policy_impl.py")
finally:
    if previous_route is None:
        sys.modules.pop("route_base",None)
    else:
        sys.modules["route_base"] = previous_route


class Frozen:
    """Weight tensors are shared; observation-dependent caches belong to each actor."""
    def __init__(self):
        types={"I":i.Network,"H":h.Network,"L":l.Network,"C":c.PhysicalNet,"G":g.Model}
        self.nets={}
        for key,(path,expected) in WEIGHTS.items():
            if sha(path)!=expected:
                raise ValueError(f"{key} weight digest mismatch")
            model=types[key]()
            model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            self.nets[key]=model.requires_grad_(False).eval()


DIM = 18


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(DIM,3,bias=False)
        self.hidden=nn.Linear(DIM,12)
        self.output=nn.Linear(12,3)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer("threshold",torch.tensor([.90,.70,.75]))

    def forward(self,x):
        probabilities=torch.stack((x[...,0],x[...,8],x[...,5]+x[...,6]),dim=-1)
        prior=5*(probabilities-self.threshold)
        return prior+self.linear(x)+self.output(torch.tanh(self.hidden(x)))

    def physical_probabilities(self,x,commands):
        scores=self(x)
        value,offset=scores.max(-1)
        candidate=commands.gather(1,(offset+1).unsqueeze(-1)).squeeze(-1)
        take=value.sigmoid().unsqueeze(-1)
        returning=nn.functional.one_hot(commands[:,0].long(),8)
        switching=nn.functional.one_hot(candidate.long(),8)
        return (1-take)*returning+take*switching

    def physical_decisions(self,x,commands):
        value,offset=self(x).max(-1)
        candidate=commands.gather(1,(offset+1).unsqueeze(-1)).squeeze(-1)
        return torch.where(value>0,candidate,commands[:,0])


class Actor:
    def __init__(self,net,frozen,*,mode="full"):
        self.net=net.cpu().eval()
        self.mode=mode
        models=frozen.nets
        self.base=i.Policy(models["I"])
        self.wall=h.Policy(models["H"])
        self.wall.encoder=self.base.encoder
        self.lane=l.Policy(models["L"])
        self.completion=models["C"]
        self.family=g.Policy(models["G"])
        self.features=lru_cache(maxsize=128)(self._features)
        self.move=lru_cache(maxsize=256)(self._move)
        self.decision=lru_cache(maxsize=256)(self._decision)

    def _features(self,view):
        if type(view) is not BlindView:
            raise TypeError("Expected E-0018 BlindView")
        prob=self.family.probs(view)
        w,hh=len(view.memory[0]),len(view.memory)
        known=1-sum(row.count("?") for row in view.memory)/(w*hh)
        legal=sum("#" not in (view.window[1+dy][1+dx],view.window[1+dy][1],view.window[1][1+dx])
                  for dx,dy in OFFSETS)
        scalar=(known,legal/8,np.log1p(view.fuel_distance or 0)/5,np.log1p(view.repair_distance or 0)/5,
                view.fuel_distance is not None,view.repair_distance is not None,
                max(abs(view.dx),abs(view.dy))/max(w,hh),-np.sum(prob*np.log(np.maximum(prob,1.e-9)))/np.log(10))
        return np.asarray((*prob,*scalar),np.float32)

    @torch.inference_mode()
    def _move(self,expert,view):
        if expert==3:
            xx,prior=c.encode(view)
            return int(self.completion(torch.from_numpy(xx),torch.from_numpy(prior)).argmax())
        return MOVES.index((self.base,self.wall,self.lane)[expert](view))

    @torch.inference_mode()
    def _decision(self,view):
        base=self.move(0,view)
        if self.mode=="base":
            return base,base,0
        scores=self.net(torch.from_numpy(self.features(view))).numpy()
        if self.mode=="no_c":
            scores=scores[:2]
        index=int(scores.argmax())
        expert=index+1 if scores[index]>0 or self.mode=="force" else 0
        return self.move(expert,view),base,expert

    def __call__(self,view):
        return MOVES[self.decision(view)[0]]


def load_policy(weights_path):
    torch.set_num_threads(1)
    net=Selector()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Actor(net,Frozen())
