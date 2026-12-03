"""Public G05 intervention actor. Every score is recomputed from one BlindView."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location("e60_features",ROOT/"results/E-0042/policy_impl.py")
features=importlib.util.module_from_spec(spec);spec.loader.exec_module(features)
BlindView,MOVES=features.BlindView,features.MOVES
G=features.G
GWEIGHTS,ZWEIGHTS=features.GWEIGHTS,features.ZWEIGHTS


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(features.DIM,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.quality=nn.Linear(32,1)
        self.need=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.quality.weight);nn.init.zeros_(self.quality.bias)
        nn.init.zeros_(self.need[-1].weight);nn.init.constant_(self.need[-1].bias,-4.)
        self.register_buffer("threshold",torch.tensor(0.))

    def parts(self,x,base,legal):
        h=self.encode(x);quality=self.quality(h).squeeze(-1)
        index=base.long()[...,None,None].expand(*base.shape,1,32)
        chosen=h.gather(-2,index).squeeze(-2)
        pooled=h.masked_fill(~legal.unsqueeze(-1),-1.e4).amax(-2)
        need=self.need(torch.cat((chosen,pooled),-1)).squeeze(-1)
        isbase=torch.arange(8,device=x.device)==base.unsqueeze(-1)
        alternatives=legal&~isbase
        return need,quality,alternatives,isbase

    def forward(self,x,base,legal):
        need,q,alt,default=self.parts(x,base,legal)
        shift=q.masked_fill(~alt,-1.e4).amax(-1,keepdim=True)
        changed=(need-self.threshold).unsqueeze(-1)+(q-shift)
        return torch.where(default,0.,changed).masked_fill(~legal,-1.e4)


def pick(z,base):
    return int(base) if z[int(base)]>=z.max() else int(z.argmax())


class Policy:
    def __init__(self,net):
        self.net=net.eval()
        self.encoder=features.Policy(features.Model())
        self.inputs=lru_cache(maxsize=128)(self._inputs)
        self.scores=lru_cache(maxsize=128)(self._scores)

    def _inputs(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        x,prior,m=self.encoder.inputs(v)
        return x,np.asarray(prior.argmax(),dtype=np.int64),m

    @torch.inference_mode()
    def _scores(self,v):
        return self.net(*(torch.from_numpy(a) for a in self.inputs(v))).numpy()

    def __call__(self,v):return MOVES[pick(self.scores(v),self.inputs(v)[1])]


def load_policy(weights_path):
    torch.set_num_threads(1);m=Network()
    m.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(m)
