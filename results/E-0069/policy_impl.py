from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE),str(ROOT/"results/E-0018"),str(ROOT)]
from guard_base import PhysicalNet,GuardedPolicy
from policy import MOVES,OFFSETS,BlindView,edges


@lru_cache(maxsize=48)
def goal_distance(memory,target):
    h,w = len(memory),len(memory[0])
    cells = np.frombuffer("".join(memory).encode(),np.uint8)
    src,dst,c1,c2 = edges(h,w)
    diagonal = (src!=c1)&(src!=c2)
    wall = cells==ord("#")
    unknown = cells==ord("?")
    allow = ~(wall[src]|wall[dst]|wall[c1]|wall[c2])
    cost = 1+.8*(unknown[dst]|(diagonal & (unknown[c1]|unknown[c2])))
    reverse = csr_matrix((cost[allow],(dst[allow],src[allow])),shape=(w*h,w*h))
    return dijkstra(reverse,indices=target)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard = PhysicalNet().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(8,24),nn.Tanh(),nn.Linear(24,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,f,p,m):
        return (p+3*self.head(f).squeeze(-1).tanh()).masked_fill(~m,-torch.inf)


class Policy:
    def __init__(self,model):
        self.model = model
        self.guard = GuardedPolicy(model.guard)
        self.encode = lru_cache(maxsize=256)(self._encode)
        self.output = lru_cache(maxsize=256)(self._output)

    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:
            raise TypeError("expected BlindView")
        xx,old,_,target = self.guard.inputs(v)
        base = int(self.model.guard(torch.from_numpy(xx),torch.from_numpy(old)).argmax())
        f = np.zeros((8,8),np.float32)
        mask = np.zeros(8,bool)
        mask[base] = True
        prior = np.zeros(8,np.float32)
        prior[base] = .05
        if max(abs(v.dx),abs(v.dy))<=1:
            return f,prior,mask,base
        x,y = v.position
        h,w = len(v.memory),len(v.memory[0])
        ids = [i for i,(dx,dy) in enumerate(OFFSETS)
               if "#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx])]
        if base not in ids or len(ids)<2:
            return f,prior,mask,base
        dist = goal_distance(v.memory,target)
        costs = {i:1+dist[(y+OFFSETS[i,1])*w+x+OFFSETS[i,0]] for i in ids}
        alternatives = [i for i in ids if i!=base and np.isfinite(costs[i]) and np.isfinite(costs[base])
                        and abs(costs[i]-costs[base])<=1+1e-8]
        if not alternatives:
            return f,prior,mask,base
        alt = min(alternatives,key=lambda a:(round(costs[a],8),a))
        mask[alt] = True
        ty,tx = divmod(target,w)
        gx,gy = x+v.dx,y+v.dy
        kind = 0 if (tx,ty)==(gx,gy) else (.5 if v.memory[ty][tx]=="F" else 1.)
        previous = v.last_move.value if v.moved and v.last_move is not None else (0,0)
        for i in (base,alt):
            dx,dy = MOVES[i].value
            nx,ny = x+dx,y+dy
            reveals = any("?" in line[max(0,nx-1):nx+2] for line in v.memory[max(0,ny-1):ny+2])
            f[i] = [i==base,costs[i]-costs[base],reveals,previous==(-dx,-dy),previous==(dx,dy),
                    (dx*(tx-x)+dy*(ty-y))/max(1,abs(tx-x)+abs(ty-y)),
                    max(abs(tx-x),abs(ty-y))-max(abs(tx-nx),abs(ty-ny)),kind]
        return f,prior,mask,base

    @torch.no_grad()
    def _output(self,v):
        f,p,m,base = self.encode(v)
        if m.sum()==1:
            return base,None
        device = next(self.model.head.parameters()).device
        args = [torch.as_tensor(z,device=device) for z in (f,p,m)]
        logits = self.model(*args)
        prob = (logits/.7).softmax(-1).cpu().numpy().astype(float)
        cdf = np.cumsum(prob/prob.sum())
        cdf[np.flatnonzero(m)[-1]:] = 1.
        return int(logits.argmax()),cdf

    def __call__(self,v):
        return MOVES[self.output(v)[0]]


def load_policy(weights_path):
    net = Model()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
