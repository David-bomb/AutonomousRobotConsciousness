"""Receding-horizon waypoint and action heads using only the current BlindView."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]
from policy import MOVES, OFFSETS, BlindView, edges
from guard_base import GuardedPolicy, PhysicalNet

RADIUS=8
SIZE=17
NUM=SIZE*SIZE
CENTER=NUM//2
SYMBOL=np.zeros(256,np.uint8)
for i,s in enumerate("?#.FRB",1):SYMBOL[ord(s)]=i


def board_from_view(view):
    if type(view) is not BlindView:raise TypeError("expected BlindView")
    height=len(view.memory);width=len(view.memory[0])
    encoded=SYMBOL[np.frombuffer("".join(view.memory).encode("ascii"),np.uint8)].reshape(height,width)
    if not encoded.all():raise ValueError("unrecognized memory symbol")
    x,y=view.position
    encoded[y+view.dy,x+view.dx]=6
    return encoded


@lru_cache(maxsize=256)
def regions(height,width):
    y,x=np.indices((height,width))
    bins=((9*y//height)*9+9*x//width).ravel()
    return bins,np.maximum(1,np.bincount(bins,minlength=81))[:,None]


def features(view,board=None):
    if board is None:board=board_from_view(view)
    h,w=board.shape;x,y=view.position
    local=np.zeros((SIZE,SIZE),np.uint8)
    x0=max(0,x-RADIUS);x1=min(w,x+RADIUS+1)
    y0=max(0,y-RADIUS);y1=min(h,y+RADIUS+1)
    local[y0-y+RADIUS:y1-y+RADIUS,x0-x+RADIUS:x1-x+RADIUS]=board[y0:y1,x0:x1]
    bins,counts=regions(h,w)
    global_map=(np.bincount(bins*7+board.ravel(),minlength=81*7).reshape(81,7)/counts)
    sensors=(view.fuel_distance,view.repair_distance)
    scalars=np.array([x/max(1,w-1),y/max(1,h-1),view.dx/w,view.dy/h,
                      np.log1p(w)/5,np.log1p(h)/5,*[np.log1p(d)/5 if d is not None else -1 for d in sensors],
                      *[float(view.last_move is m) for m in MOVES],float(view.moved is True),float(view.moved is None)],np.float32)
    legal=np.array([all(view.window[j][i]!="#" for j,i in ((1+dy,1+dx),(1,1+dx),(1+dy,1)))
                    for dx,dy in OFFSETS],bool)
    return local,global_map.T.reshape(7,9,9).astype(np.float16),scalars,legal


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.overview=nn.Sequential(nn.Conv2d(7,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,stride=2,padding=1),
                                    nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(144,32))
        self.context=nn.Sequential(nn.Linear(50,32),nn.SiLU(),nn.Linear(32,32))
        self.stem=nn.Conv2d(9,32,3,padding=1)
        self.blocks=nn.ModuleList(nn.Conv2d(32,32,3,padding=d,dilation=d) for d in (1,2,4,2))
        self.point=nn.Conv2d(32,1,1)
        self.direct=nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,8))
        y,x=torch.meshgrid(torch.linspace(-1,1,SIZE),torch.linspace(-1,1,SIZE),indexing="ij")
        self.register_buffer("xy",torch.stack([x,y])[None])

    def forward(self,local,overview,scalar,legal):
        symbols=F.one_hot(local.long(),7).permute(0,3,1,2).float()
        ctx=self.context(torch.cat([self.overview(overview.float()),scalar.float()],1))
        z=F.silu(self.stem(torch.cat([symbols,self.xy.expand(len(local),-1,-1,-1)],1))+ctx[:,:,None,None])
        for conv in self.blocks:z=z+F.silu(conv(z))
        direct=self.direct(torch.cat([z[:,:,RADIUS,RADIUS],z.mean((2,3)),ctx],1))
        point=self.point(z).flatten(1)
        return direct.masked_fill(~legal,-1e4),point.masked_fill(((local==0)|(local==2)).flatten(1),-1e4)


def waypoint_vote(local,legal,point,details=False):
    valid=(local!=2)&(local!=0)
    source,target,s1,s2=edges(SIZE,SIZE);v=valid.ravel()
    keep=v[source]&v[target]&v[s1]&v[s2]
    costs=np.where(local.ravel()==1,1.5,1.)
    graph=csr_matrix((costs[target[keep]],(source[keep],target[keep])),shape=(NUM,NUM))
    ids=np.flatnonzero(legal)
    probs=np.zeros(8,np.float64)
    if not len(ids):return (probs,0.) if details else probs
    at=CENTER+OFFSETS[ids,0]+SIZE*OFFSETS[ids,1]
    lengths=dijkstra(graph,directed=True,indices=at)+costs[at,None]
    shortest=lengths.min(0)
    tied=(lengths==shortest)&np.isfinite(shortest)
    tied[:,CENTER]=False
    probs[ids]=(tied/np.maximum(1,tied.sum(0)))@point
    mass=float(probs.sum())
    if mass:probs/=mass
    return (probs,mass) if details else probs


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard=PhysicalNet().requires_grad_(False)
        self.spatial=Spatial()
        self.select=nn.Sequential(nn.Linear(42,16),nn.Tanh(),nn.Linear(16,8))
        nn.init.zeros_(self.select[-1].weight);nn.init.zeros_(self.select[-1].bias)
        self.register_buffer("mode",torch.tensor(0))

    def forward(self,ctx,prior,legal):
        return (prior+3*self.select(ctx).tanh()).masked_fill(~legal,-1e4)


class Encoder:
    def __init__(self,net,mode,guard_mass=.30):
        self.net=net;self.mode=mode;self.guard_mass=guard_mass
        self.guard=GuardedPolicy(net.guard)
        self.encode=lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _encode(self,v):
        guard=np.zeros(8,np.float32)
        if self.guard_mass or self.mode=="off":
            x,prior,_,_=self.guard.inputs(v)
            a=int(self.net.guard(torch.from_numpy(x),torch.from_numpy(prior)).argmax())
            guard[a]=1.
        local,overview,scalar,legal=features(v)
        if self.mode=="off":
            logits=np.full(8,-10000.,np.float32);logits[a]=0.
            return np.zeros(42,np.float32),logits,legal
        inputs=[torch.from_numpy(k[None]) for k in (local,overview,scalar,legal)]
        direct,point=self.net.spatial(*inputs)
        direct=direct[0].softmax(-1).numpy()
        waypoint=waypoint_vote(local,legal,point[0].softmax(-1).numpy())
        if not waypoint.any():waypoint=direct.copy()
        proposal={"direct":direct,"waypoints":waypoint,"mix":(direct+waypoint)*.5}[self.mode]
        logits=np.log(np.maximum(1e-10,proposal+self.guard_mass*guard)).astype(np.float32)
        return np.r_[direct,waypoint,guard,scalar].astype(np.float32),logits,legal


MODES=("direct","waypoints","mix")


class Policy:
    def __init__(self,net):
        self.net=net.eval();self.enc=Encoder(net,MODES[int(net.mode)])

    @torch.no_grad()
    def __call__(self,v):
        return MOVES[int(self.net(*(torch.from_numpy(q) for q in self.enc.encode(v))).argmax())]


def load_policy(weights_path):
    net=Network()
    net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(net)
