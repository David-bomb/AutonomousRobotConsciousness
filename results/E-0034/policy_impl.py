"""When to follow a proposal, based only on what the current BlindView reveals."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from policy import MOVES, OFFSETS, BlindView, edges
from guard_base import GuardedPolicy, PhysicalNet
from spatial_base import Encoder as DenseEncoder, Network as DenseNet


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard=PhysicalNet().requires_grad_(False)
        self.dense=DenseNet().requires_grad_(False)
        self.select=nn.Sequential(nn.Linear(18,24),nn.Tanh(),nn.Linear(24,2))
        nn.init.zeros_(self.select[-1].weight);nn.init.zeros_(self.select[-1].bias)

    def forward(self,ctx,prior,actions):
        correction=3*self.select(ctx).tanh()
        score=prior+torch.cat([torch.zeros_like(correction[...,:1]),correction],dim=-1)
        slots=torch.arange(8,device=score.device)
        return torch.where(actions.unsqueeze(-1)==slots,score.unsqueeze(-1),-10000.).amax(-2)


def shorter_return(view, target, backward, onward):
    """Certify a shorter return to this exact site with uncapped path lengths."""
    h, w = len(view.memory), len(view.memory[0])
    cells = np.frombuffer("".join(view.memory).encode("ascii"), np.uint8)
    x, y = view.position
    position = y*w+x
    s, e, p, q = edges(h, w)
    usable = (s != position) & (e != position)
    for vertices in (s, e, p, q):
        usable &= cells[vertices] != ord("#")
    known = usable.copy()
    for vertices in (s, e, p, q):
        known &= cells[vertices] != ord("?")
    def length(mask, action):
        dx, dy = OFFSETS[action]
        graph = csr_matrix((np.ones(mask.sum()), (s[mask], e[mask])), shape=(h*w,h*w))
        return dijkstra(graph, indices=target, unweighted=True)[(y+dy)*w+x+dx]
    return length(known, backward) < length(usable, onward)


class Encoder:
    def __init__(self,net,mode="both"):
        self.net=net
        self.mode=mode
        self.guard=GuardedPolicy(net.guard)
        self.dense=DenseEncoder(net.dense)
        self.encode=lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        x,old,_,target=self.guard.inputs(v)
        b=int(self.net.guard(torch.from_numpy(x),torch.from_numpy(old)).argmax())
        actions=np.array([b,b,b],np.int64)
        prior=np.array([0.,-10000.,-10000.],np.float32)
        ctx=np.zeros(18,np.float32)
        if self.mode=="off":return ctx,prior,actions
        px,py=v.position;w=len(v.memory[0]);h=len(v.memory)
        tx,ty=target%w,target//w
        goal=(px+v.dx,py+v.dy)
        symbol="B" if (tx,ty)==goal else v.memory[ty][tx]
        fuel,repair=v.fuel_distance,v.repair_distance

        legal=[];reveal=np.zeros(8,np.float32)
        for i,(dx,dy) in enumerate(OFFSETS):
            if "#" in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx]):continue
            legal.append(i);nx,ny=px+dx,py+dy
            reveal[i]=sum(row[max(0,nx-1):nx+2].count("?") for row in v.memory[max(0,ny-1):ny+2])
        margin=0.;z=b
        if self.mode in ("dense","both") and len(legal)>1 and reveal.max()>0:
            _,proposal,_=self.dense.encode(v)
            z=int(proposal.argmax())
            top=np.sort(proposal[legal]);margin=float(min(6.,top[-1]-top[-2]))
            if z!=b and reveal[z]>0 and x[z,7]>.5:
                prior[1]=max(-4.,min(4.,margin-1.3));actions[1]=z
        reverse=-1;immediate=False
        if v.moved and v.last_move is not None:
            dx,dy=v.last_move.value
            reverse=next(i for i,offset in enumerate(MOVES) if offset.value==(-dx,-dy))
            immediate=v.memory[py][px] in "FR" or v.memory[py-dy][px-dx] in "FR"
        is_back=b==reverse
        if self.mode in ("corridor","both") and len(legal)==2 and is_back and not immediate:
            onward=next(i for i in legal if i!=reverse)
            certified=shorter_return(v,target,b,onward)
            if x[onward,7]>.5 and not certified:
                prior[2]=.45;actions[2]=onward
        ctx[:]=[symbol=="B",symbol=="F",symbol=="R",len(legal)/8,margin/3,
            reveal[b]/5,reveal[z]/5,is_back,immediate,prior[1]>-999,prior[2]>-999,
            -1 if fuel is None else min(3,fuel/40),-1 if repair is None else min(3,repair/40),
            min(2.,max(abs(v.dx),abs(v.dy))/30),x[b,7],x[b,19],
            x[b,9],np.mean([s.count("?") for s in v.memory])/w]
        return ctx,prior,actions


class Policy:
    def __init__(self,net,mode="both"):
        self.net=net;self.encoder=Encoder(net,mode)
    @torch.no_grad()
    def __call__(self,v):
        return MOVES[int(self.net(*(torch.from_numpy(t) for t in self.encoder.encode(v))).argmax())]


def load_policy(weights_path):
    net=Network()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
