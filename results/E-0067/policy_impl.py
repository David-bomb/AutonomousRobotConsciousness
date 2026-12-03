"""A physical residual conditioned on full sampled separator layouts."""
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn
from policy import BlindView, MOVES, OFFSETS, edges
from guard_base import GuardedPolicy, PhysicalNet
from separators import completions


def graph(grid):
    h,w = grid.shape
    src,dst,left,right = edges(h,w)
    road = grid.ravel()
    valid = road[src] & road[dst] & road[left] & road[right]
    return csr_matrix((np.ones(valid.sum(),np.uint8),(src[valid],dst[valid])),shape=(h*w,h*w))


@lru_cache(maxsize=24)
def distances(memory, goal, target):
    worlds, stats = completions(memory, goal)
    if not worlds:
        return None
    cells = np.frombuffer("".join(memory).encode("ascii"),np.uint8)
    fuel = np.flatnonzero(cells==ord("F"))
    repair = np.flatnonzero(cells==ord("R"))
    targets = np.r_[target, fuel, repair]
    fields = []
    for z in worlds:
        ds = dijkstra(graph(z), indices=targets, unweighted=True)
        fuel_field = ds[1:1+len(fuel)].min(0) if len(fuel) else np.zeros(ds.shape[1])
        repair_field = ds[1+len(fuel):].min(0) if len(repair) else np.zeros(ds.shape[1])
        fields.append(np.stack((ds[0],fuel_field,repair_field)))
    return np.stack(fields),stats


def public_input(v):
    if type(v) is not BlindView:
        raise TypeError("expected BlindView")
    x,y = v.position
    w = len(v.memory[0])
    legal = np.array(["#" not in (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1])
                      for dx,dy in OFFSETS])
    return (x+v.dx,y+v.dy), y*w+x, legal


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard = PhysicalNet().requires_grad_(False)
        self.recognize = nn.Sequential(nn.Linear(9,24),nn.SiLU(),nn.Linear(24,1))
        self.adjust = nn.Sequential(nn.Linear(19,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)
        self.register_buffer("gain",torch.tensor(1.))
        self.register_buffer("equal",torch.tensor(False))

    def forward(self,features,base):
        membership = self.recognize(features[...,0,:9]).squeeze(-1)
        delta = 4*self.adjust(features).squeeze(-1).tanh()
        return base + self.gain * membership.sigmoid().unsqueeze(-1) * delta, membership


class Policy:
    def __init__(self,model):
        self.model = model.eval()
        self.base = GuardedPolicy(model.guard)

    @torch.no_grad()
    def inputs(self,v,equal=None):
        goal,pos,legal = public_input(v)
        x,prior,_,target = self.base.inputs(v)
        actual = self.model.guard(torch.from_numpy(x),torch.from_numpy(prior)).numpy()
        original = int(actual.argmax())
        # A clipped legal alternative stays strictly below the original maximum.
        score = np.where(legal,np.maximum(-3.,actual-actual.max()),-10000.).astype(np.float32)
        if not legal.any():
            score[original]=0
        packed = distances(v.memory,goal,target)
        if packed is None or target==pos or not legal.any():
            return None,score,target
        ds,stats = packed
        error = np.zeros(len(ds))
        for i,reading in enumerate((v.fuel_distance,v.repair_distance),1):
            if reading is not None:
                error += abs(ds[:,i,pos]-reading)
        logs = -(error-error.min())/2
        importance = np.exp(logs)
        importance /= importance.sum()
        if equal is None:
            equal = bool(self.model.equal)
        confidence = [float((error==0).mean()),min(1.,error.min()/20),float(importance.max()),float((error<=2).mean())]
        if equal:
            importance[:] = 1/len(ds)
            confidence = [0.,0.,1/len(ds),0.]
        actions = np.flatnonzero(legal)
        width = len(v.memory[0])
        dest = pos + OFFSETS[actions,1]*width + OFFSETS[actions,0]
        regret = 1+ds[:,0,dest]-ds[:,0,pos,None]
        if not np.all((regret>=0)&(regret<=2)):
            raise ValueError("invalid distance on a physically legal edge")
        optimal = regret==0
        features = np.zeros((8,19),np.float32)
        features[:,:9] = [*stats,*confidence]
        features[actions,9:] = np.stack((optimal.mean(0),regret.mean(0)/2,importance@optimal,importance@regret/2,
                                          regret.min(0)/2,regret.max(0)/2,score[actions]/3,
                                          actions==original,actions>=4,np.ones(len(actions))),axis=-1)
        return features,score,target

    @torch.no_grad()
    def __call__(self,v):
        x,s,_ = self.inputs(v)
        if x is None:
            return MOVES[int(s.argmax())]
        logits,_ = self.model(torch.from_numpy(x),torch.from_numpy(s))
        return MOVES[int(logits.argmax())]


def load_policy(weights_path):
    m=Model()
    m.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(m)
