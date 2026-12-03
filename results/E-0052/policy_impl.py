"""Eight physical scores computed from a single official BlindView."""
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
E47=ROOT/"results/E-0047"
BASE=E47/"runs/J03/frozen.pt"
BASE_SHA="2d0bc2b3ec32a79354733d5c71079cb46049eed8764dbf85b9a964047f84684c"
sys.path.insert(0,str(E47))
spec=importlib.util.spec_from_file_location("e52_waypoints",E47/"policy_impl.py")
warm=importlib.util.module_from_spec(spec);spec.loader.exec_module(warm)
BlindView,MOVES,OFFSETS=warm.BlindView,warm.MOVES,warm.OFFSETS
DIM=116


@lru_cache(maxsize=1)
def frozen():
    if hashlib.sha256(BASE.read_bytes()).hexdigest()!=BASE_SHA:raise ValueError("E47 base changed")
    m=warm.Network()
    m.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    return m.requires_grad_(False).eval()


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(DIM,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)

    def forward(self,x,prior,legal):
        residual=5*torch.tanh(self.layers(x).squeeze(-1)/5)
        return (prior+residual).masked_fill(~legal,-1e4)


class Policy:
    def __init__(self,head):
        self.head=head.eval()
        self.base=frozen()
        self.encoder=warm.Encoder(self.base,warm.MODES[int(self.base.mode)])
        self.encoder.guard.inputs=lru_cache(maxsize=96)(self.encoder.guard.inputs)
        self.inputs=lru_cache(maxsize=96)(self._inputs)
        self.scores=lru_cache(maxsize=96)(self._scores)

    @torch.inference_mode()
    def _inputs(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        ctx,prior,legal=self.encoder.encode(v)
        z=self.base(*(torch.from_numpy(a) for a in (ctx,prior,legal))).numpy()
        route,_,_,target=self.encoder.guard.inputs(v)
        x,y=v.position;w=len(v.memory[0]);h=len(v.memory)
        tx,ty=target%w,target//w
        dest=np.array([v.window[1+dy][1+dx] for dx,dy in OFFSETS])
        feat=np.empty((8,DIM),np.float32)
        feat[:,:58]=route;feat[:,58:100]=ctx
        feat[:,100:103]=np.stack((ctx[:8],ctx[8:16],ctx[16:24]),axis=1)
        feat[:,103:109]=dest[:,None]==np.array(list("?#.FRB"))[None,:]
        feat[:,109:111]=OFFSETS
        feat[:,111]=max(abs(tx-x),abs(ty-y))-np.maximum(abs(tx-x-OFFSETS[:,0]),abs(ty-y-OFFSETS[:,1]))
        feat[:,112]=float(v.memory[ty][tx]=="F");feat[:,113]=float(v.memory[ty][tx]=="R")
        feat[:,114]=[sum(row[max(0,x+dx-1):min(w,x+dx+2)].count("?") for row in
                       v.memory[max(0,y+dy-1):min(h,y+dy+2)]) / 5 for dx,dy in OFFSETS]
        feat[:,115]=np.maximum(-10,z-z.max())/10
        return feat,z,legal

    @torch.inference_mode()
    def _scores(self,v):
        return self.head(*(torch.from_numpy(a) for a in self.inputs(v))).numpy()

    def __call__(self,v):return MOVES[int(self.scores(v).argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    model=Head()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(model)
