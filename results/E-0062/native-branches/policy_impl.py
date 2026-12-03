"""CT-v2. Physical comparison of a public baseline move with a tree recommendation."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from policy import MOVES, BlindView
from branch_checks import choose_command
from core62 import Model as Base, Geometry, root, reductions, channels

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Base().requires_grad_(False)
        self.head=nn.Sequential(nn.Linear(70,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("margin",torch.tensor(.1))
    def benefit(self,x):return 4*torch.tanh(self.head(x).squeeze(-1))
    def forward(self,x):return self.benefit(x)-self.margin

class Policy:
    def __init__(self,net,mode="contingent"):
        if mode not in ("open","contingent"):raise ValueError("Unsupported mode")
        self.net=net;self.mode=mode;self.geometry=Geometry(net.base.legacy)
    @torch.inference_mode()
    def features(self,v,both=False):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        x,b,_,target=self.geometry.inputs(v);legal=b>-999
        tree=root(v,self.net.base,target)
        if tree is None:oo=np.zeros(8);cv=oo
        elif both or self.mode=="contingent":oo,cv,_=reductions(tree)
        else:
            oo=tree.u.mean(axis=(0,1),dtype=np.float64).max(-1)
            cv=oo
        f_open=channels(oo,oo,legal,tree is not None)
        geometry=np.concatenate((x,f_open),axis=1)
        baseline=int(self.net.base(torch.from_numpy(geometry),torch.from_numpy(b)).argmax())
        allowed=np.flatnonzero(legal)
        def candidate(val,fields):
            suggested=int(allowed[np.argmax(val[allowed])]) if tree is not None and len(allowed)>1 else baseline
            return suggested,np.concatenate((x[suggested],fields[suggested],fields[baseline])).astype(np.float32)
        open_s=candidate(oo,f_open)
        if self.mode=="open" and not both:return baseline,open_s,tree is not None
        contingency=candidate(cv,channels(oo,cv,legal,tree is not None))
        if both:return baseline,open_s,contingency,tree is not None
        return baseline,contingency,tree is not None
    @torch.inference_mode()
    def __call__(self,v):
        b,(a,x),_=self.features(v)
        if a == b:
            return MOVES[b]
        return MOVES[choose_command(b, a, self.net(torch.from_numpy(x)).item())]
def load_policy(weights_path):
    net=Model();net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return lru_cache(maxsize=256)(Policy(net.eval()))
