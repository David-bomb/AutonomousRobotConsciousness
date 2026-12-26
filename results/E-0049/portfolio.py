"""Recompute the expert from present public landmarks on every call."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
import torch
from landmarks import ROOT,Selector,static_features
from policy import MOVES

R=ROOT/"results"
E42=R/"E-0042/policy_impl.py"
WEIGHTS=(R/"E-0021/conditional/runs/dagger-frozen.pt",R/"E-0024/runs/L02/frozen.pt",
         R/"E-0027/runs/Q04T/u6.pt",R/"E-0035/runs/P03D/frozen.pt")
PINS=("a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
      "507043cec4a4ec466222f34d7ff66ef6c0463eb97e9c2793c61ccf80bb917475",
      "12c587c07782311580ed5f2d66e3fb80841583e8619b9a02f32aa501028ec647",
      "179061155618109921493cda21436dfab09e94f573e55bbdb4f17a70f235a762")
WIDTH=70


@lru_cache(maxsize=1)
def machines():
    if hashlib.sha256(E42.read_bytes()).hexdigest()!="b8176bf53fb42868c8705ebf06382336218d000a3da1f3e6a87daf345bfe5193":
        raise ValueError("unapproved feature module")
    for path,expected in zip(WEIGHTS,PINS):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(path)
    spec=importlib.util.spec_from_file_location("e49_base42",E42)
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    terrace=base.load_source("e49_terraces",R/"E-0024/policy_impl.py")
    rooms=base.load_source("e49_rooms",R/"E-0027/policy_impl.py")
    frontier=base.load_source("e49_field",R/"E-0035/policy_impl.py")
    return ((base.guard.GuardedPolicy,base.frozen()[0]),(terrace.Policy,terrace.load_policy(WEIGHTS[1]).net),
            (rooms.Policy,rooms.load_policy(WEIGHTS[2]).head),(frontier.Policy,frontier.load_policy(WEIGHTS[3]).net))


class Policy:
    def __init__(self,model,noise=None):
        self.net=model
        self.noise=np.zeros(4,np.float32) if noise is None else np.asarray(noise,np.float32)
        self.actors=[factory(net) for factory,net in machines()]
        self._scores=lru_cache(maxsize=8)(self._fixed_scores)

    @torch.no_grad()
    def _fixed_scores(self,features):
        x=torch.tensor(features,device=next(self.net.parameters()).device,dtype=torch.float32)
        return self.net(x).cpu().numpy()

    def choice(self,v):
        x=static_features(v)
        return int((self._scores(tuple(map(float,x)))/.7+self.noise).argmax())

    def physical(self,v):
        j=self.choice(v)
        return j,MOVES.index(self.actors[j](v))

    def __call__(self,v):return MOVES[self.physical(v)[1]]


def load_policy(weights_path):
    model=Selector(WIDTH)
    model.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(model.eval())
