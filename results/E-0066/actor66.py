"""D4 frame changes and native differentiable I02 actor; runtime input is an E18 BlindView."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"results/E-0058"),str(ROOT/"results/E-0047"),str(ROOT/"results/E-0018"),str(ROOT)]
from policy import MOVES,OFFSETS,BlindView
from itinerary_base import Network as RouteNet,RouteEncoder
from guard_base import PhysicalNet,GuardedPolicy

I_PATH=ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt"
G_PATH=ROOT/"results/E-0021/conditional/runs/G05-u12.pt"
I_SHA="2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"
G_SHA="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def vector(dx,dy,g):
    if g>=4:dx=-dx
    for _ in range(g%4):dx,dy=-dy,dx
    return dx,dy


def position(x,y,w,h,g):
    if g>=4:x=w-1-x
    for _ in range(g%4):
        x,y=h-1-y,x
        w,h=h,w
    return x,y


def grid(rows,g):
    if g>=4:rows=tuple(row[::-1] for row in rows)
    for _ in range(g%4):rows=tuple("".join(col) for col in zip(*rows[::-1]))
    return rows


PERM=np.array([[next(i for i,a in enumerate(MOVES) if a.value==vector(*m.value,g)) for m in MOVES] for g in range(8)])
INVERSE=np.argsort(PERM,axis=1)


def transform(v,g):
    if type(v) is not BlindView:raise TypeError("expected BlindView")
    if g==0:return v
    x,y=position(*v.position,len(v.memory[0]),len(v.memory),g)
    dx,dy=vector(v.dx,v.dy,g)
    last=None if v.last_move is None else MOVES[int(PERM[g,MOVES.index(v.last_move)])]
    return BlindView(grid(v.memory,g),grid(v.window,g),(x,y),dx,dy,v.fuel_distance,v.repair_distance,last,v.moved)


def legal_moves(v):
    mask=np.array(["#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx]) for dx,dy in OFFSETS])
    return mask


def direction_features(v):
    dx,dy=OFFSETS.T
    ux,uy=v.last_move.value if v.last_move is not None else (0,0)
    x,y=v.position;w=len(v.memory[0]);h=len(v.memory)
    reveal=[sum(row[max(0,x+a-1):x+a+2].count("?") for row in
                v.memory[max(0,y+b-1):y+b+2])/9 for a,b in OFFSETS]
    return np.stack(np.broadcast_arrays(dx,dy,dx*dy!=0,
        (v.dx*dx+v.dy*dy)/np.maximum(1.,np.sqrt((v.dx*v.dx+v.dy*v.dy)*(dx*dx+dy*dy))),
        ux*dx+uy*dy,ux*dy-uy*dx,reveal,v.dx/max(1,w),v.dy/max(1,h),float(v.moved is True)),axis=-1).astype(np.float32)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.route=RouteNet()
        self.turn=nn.Sequential(nn.Linear(25,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.turn[-1].weight);nn.init.zeros_(self.turn[-1].bias)

    def frames(self,x,prior,extra,legal):
        scores=prior+self.route.adjust(x).squeeze(-1)
        best,k=scores.max(-1)
        chosen=x.gather(-2,k[...,None,None].expand(*k.shape,1,x.shape[-1])).squeeze(-2)
        raw=best+self.turn(torch.cat([chosen,extra],dim=-1)).squeeze(-1)
        top=raw.masked_fill(~legal,-1e4).amax(-1,keepdim=True)
        return (raw-top).clamp_min(-8).masked_fill(~legal,-1e4)

    def forward(self,x,prior,extra,legal):
        # Dimensions are batch, frames, original physical actions, route kinds, features.
        scores=self.frames(x,prior,extra,legal)
        return scores.double().sort(dim=1).values.mean(1)


def initial():
    if sha(I_PATH)!=I_SHA:raise ValueError("wrong I02")
    torch.manual_seed(66001)
    net=Actor()
    net.route.load_state_dict(torch.load(I_PATH,weights_only=True,map_location="cpu"))
    return net


def guard():
    if sha(G_PATH)!=G_SHA:raise ValueError("wrong G05")
    model=PhysicalNet()
    model.load_state_dict(torch.load(G_PATH,weights_only=True,map_location="cpu"))
    return GuardedPolicy(model.eval())


def save_model(net,width,path):
    torch.save(dict(model={k:v.detach().cpu() for k,v in net.state_dict().items()},width=width),path)


def read_model(path):
    saved=torch.load(path,weights_only=True,map_location="cpu")
    net=Actor();net.load_state_dict(saved["model"])
    return net.eval(),saved["width"]


def tensors(data,device):
    return [torch.as_tensor(z,device=device) for z in data]


def aggregate(scores):
    return np.sort(np.asarray(scores,dtype=np.float64),axis=0).mean(axis=0)


def choose(scores,frame=0):
    winners=np.flatnonzero(scores==scores.max())
    return int(winners[np.argmin(PERM[frame,winners])])


class Orbit:
    def __init__(self,net,engine="I"):
        self.net=net.eval()
        self.routes=RouteEncoder() if engine=="I" else None
        self.guarded=guard() if engine=="G" else None
        self.calls=0
        self.frame_data=lru_cache(maxsize=1536)(self._frame_data)
        self.score=lru_cache(maxsize=8192)(self._score)

    def _frame_data(self,v,g):
        t=transform(v,g)
        features,prior=self.routes.encode(t)
        order=PERM[g]
        return features[order],prior[order],direction_features(t)[order],legal_moves(t)[order]

    @torch.inference_mode()
    def _score(self,v,g):
        self.calls+=1
        if self.guarded is None:
            data=self.frame_data(v,g)
            return self.net.frames(*tensors(data,"cpu")).numpy()
        t=transform(v,g)
        legal=legal_moves(t)
        if not legal.any():
            return np.full(8,-1e4,np.float32)
        features,prior,_,_=self.guarded.inputs(t)
        raw=self.guarded.net(torch.from_numpy(features),torch.from_numpy(prior)).numpy()
        centered=np.where(legal,np.maximum(-8.,raw-raw[legal].max()),-1e4)
        return centered[PERM[g]]

    def bundle(self,v,frames):
        return tuple(np.stack(xs) for xs in zip(*(self.frame_data(v,g) for g in frames)))

    def combined(self,v,frames):
        return aggregate([self.score(v,g) for g in frames])


class Policy:
    def __init__(self,net,width):
        self.orbit=Orbit(net)
        self.frames=tuple(range(width))
        self.eval_view=lru_cache(maxsize=256)(self._compute)

    def _compute(self,v):
        return self.orbit.combined(v,self.frames)

    def __call__(self,v):
        return MOVES[choose(self.eval_view(v))]


def load_policy(weights_path):
    torch.set_num_threads(1)
    net,n=read_model(weights_path)
    return Policy(net,n)
