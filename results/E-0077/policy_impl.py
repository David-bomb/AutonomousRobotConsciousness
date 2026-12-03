"""One fixed physical target; the third landmark enters only the S proposal."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"E-0070"
spec=importlib.util.spec_from_file_location("e77_progress",OLD/"policy_impl.py")
progress=importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)
base=progress.base
sys.path.insert(0,str(HERE))
from steiner import grid
from policy import BlindView,MOVES


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(20,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)

    def forward(self,features,prior,allowed):
        bias=2.25*features[...,14]+3*self.layers(features).squeeze(-1).tanh()
        return (prior+bias).masked_fill(~allowed,-1.e4)


def load_head(path):
    head=Head()
    head.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return head.eval()


class Policy:
    def __init__(self,head,mode="S",baseline=None):
        self.mode=mode
        self.head=head.cpu().eval()
        # The zero E70 residual is irrelevant here; its encoder supplies raw logits and mask.
        self.progress=progress.Policy(progress.Head(),mode="D",baseline=baseline)
        self.encode=lru_cache(maxsize=48)(self._encode)

    @torch.inference_mode()
    def target(self,v):
        x,prior,ids,*_=self.progress.encoder.encode(v)
        scores=torch.from_numpy(prior)+self.progress.baseline.planner.adjust(torch.from_numpy(x)).squeeze(-1)
        a,k=divmod(int(scores.argmax()),3)
        idx=int(ids[a,k])
        w=len(v.memory[0]);px,py=v.position
        pos=py*w+px;goal=(py+v.dy)*w+px+v.dx
        graph=grid(v.memory,goal)
        return pos,goal,int(graph.sites[idx]),k

    @torch.inference_mode()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("Expected standard BlindView")
        x,p,m,diag=self.progress.encode(v)
        pos,goal,t,k=self.target(v)
        geo=np.zeros(8,bool);l=None;value=None;changed=False
        if self.mode!="U":
            masks,l,value,_=grid(v.memory,goal).proposals(pos,t)
            geo=masks[1 if self.mode=="S" else 0]
            changed=not np.array_equal(*masks)
            if np.any(geo & ~diag[0]): raise ValueError("Nonphysical geometric proposal")
        w=len(v.memory[0]);px,py=v.position
        gap=max(abs(px-t%w),abs(py-t//w))
        vote=geo.astype(np.float32)/max(1,geo.sum())
        context=np.stack(np.broadcast_arrays(vote,geo.sum()/8,k==0,k==1,k==2,np.log1p(gap)/5),axis=-1)
        features=np.concatenate((x,context),axis=-1).astype(np.float32)
        return features,p,m,(geo,l,value,changed,t,diag[4])

    @torch.inference_mode()
    def __call__(self,v):
        x,p,m,_=self.encode(v)
        return MOVES[int(self.head(*map(torch.from_numpy,(x,p,m))).argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    return Policy(load_head(weights_path))
