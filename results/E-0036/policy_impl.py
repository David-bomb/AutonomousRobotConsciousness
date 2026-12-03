"""Stateless target-type and physical movement policy for BlindView."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R=ROOT/"results"
sys.path[:0]=[str(ROOT),str(R/"E-0018")]
from policy import MOVES, OFFSETS, BlindView, edges

I02=R/"E-0020/itinerary"
spec=importlib.util.spec_from_file_location("tb_itinerary",I02/"policy_impl.py")
itinerary=importlib.util.module_from_spec(spec)
spec.loader.exec_module(itinerary)
I02_SHA="2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"
DIM=25


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def length_bounds(view):
    h,w=len(view.memory),len(view.memory[0])
    cells=np.frombuffer("".join(view.memory).encode("ascii"),np.uint8)
    wall,unknown=cells==35,cells==63
    px,py=view.position
    cur=py*w+px
    i,j,s1,s2=edges(h,w)
    allowed=~(wall[i]|wall[j]|wall[s1]|wall[s2]) & (i!=cur) & (j!=cur)
    known=allowed & ~(unknown[i]|unknown[j]|unknown[s1]|unknown[s2])
    mask=np.array(["#" not in (view.window[1+dy][1+dx],view.window[1+dy][1],view.window[1][1+dx])
                   and 0<=px+dx<w and 0<=py+dy<h for dx,dy in OFFSETS])
    dest=cur+OFFSETS[mask,0]+w*OFFSETS[mask,1]
    limits=np.full((2,8,2),1.e4,np.float32)
    for mode,take in enumerate((allowed,known)):
        graph=csr_matrix((np.ones(int(take.sum()),np.uint8),(i[take],j[take])),shape=(w*h,w*h))
        for kind,symbol in enumerate((70,82)):
            sites=np.flatnonzero(cells==symbol)
            if len(sites):
                dist=dijkstra(graph,indices=sites,min_only=True,unweighted=True)
                limits[mode,mask,kind]=np.minimum(1+dist[dest],1.e4)
    return limits


class Encoder:
    def __init__(self):
        self.routes=itinerary.RouteEncoder()
        self.encode=lru_cache(maxsize=96)(self._encode)

    def _encode(self,v):
        if type(v) is not BlindView:
            raise TypeError("Expected current BlindView")
        route,prior=self.routes.encode(v)
        lower,upper=length_bounds(v)
        valid=prior>-9999.
        bounded=valid.copy()
        x=np.zeros((8,3,DIM),np.float32)
        x[:,:,:15]=route
        x[:,:,15]=np.clip(prior,-12.,0.)/4
        x[:,:,16]=max(abs(v.dx),abs(v.dy))/max(len(v.memory),len(v.memory[0]))
        for k,d in enumerate((v.fuel_distance,v.repair_distance),1):
            if d is None or d<=0:
                valid[:,k]=bounded[:,k]=False
                continue
            lo,hi=lower[:,k-1],upper[:,k-1]
            possible=valid[:,k] & (lo<=d)
            certified=possible & (hi==d)
            chosen=certified if certified.any() else possible
            if chosen.any():
                bounded[:,k]=chosen
            x[:,k,17:]=np.column_stack((np.clip(lo-d,-10,10)/5,np.clip(hi-d,-10,10)/5,
                    hi<9999,possible,certified,np.full(8,min(d,150)/50),
                    np.full(8,certified.any()),np.full(8,not chosen.any())))
        return x,prior,valid,bounded


def head():
    model=nn.Sequential(nn.Linear(DIM,40),nn.Tanh(),nn.Linear(40,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=itinerary.Network().requires_grad_(False)
        self.types=head()
        self.moves=head()

    def forward(self,x,prior,valid,bounded):
        raw=self.base.adjust(x[...,:15]).squeeze(-1)+prior
        value,index=raw.masked_fill(~valid,-1.e4).max(dim=-2)
        gather=index.unsqueeze(-2).unsqueeze(-1).expand(*index.shape[:-1],1,3,DIM)
        best=x.gather(-3,gather).squeeze(-3)
        types=(value+6*self.types(best).squeeze(-1).tanh()).masked_fill(~valid.any(-2),-1.e4)
        moves=(raw+5*self.moves(x).squeeze(-1).tanh()).masked_fill(~bounded,-1.e4)
        return types,moves.transpose(-2,-1)


def initial():
    p=I02/"runs/I02/frozen.pt"
    if sha(p)!=I02_SHA:
        raise ValueError("I02 changed")
    torch.manual_seed(3602)
    net=Network()
    net.base.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
    return net.eval()


def tensors(data,device="cpu"):
    return tuple(torch.as_tensor(item,device=device) for item in data)


class Actor:
    def __init__(self,net,guard=True):
        self.net=net.cpu().eval()
        self.guard=guard
        self.encoder=Encoder()

    @torch.inference_mode()
    def scores(self,view,guard=None):
        x,prior,valid,bounded=self.encoder.encode(view)
        enabled=self.guard if guard is None else guard
        t,m=self.net(*tensors((x,prior,valid,bounded if enabled else valid)))
        return t,m

    def __call__(self,view):
        t,m=self.scores(view)
        return MOVES[int(m[int(t.argmax())].argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    net=Network()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Actor(net)
