"""Public, deterministic, destination-conditioned first-move costs."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from mass_policy import Encoder
from policy import BlindView, MOVES, OFFSETS, edges
from service_expert import Network as ServiceNetwork, site_features


@lru_cache(maxsize=8)
def exact_bounds(memory, goal):
    h,w = len(memory),len(memory[0])
    cells = np.frombuffer("".join(memory).encode(),np.uint8).copy()
    cells[goal] = ord("B")
    sites = np.r_[goal,np.flatnonzero(cells==ord("F")),np.flatnonzero(cells==ord("R"))]
    start,end,side1,side2 = edges(h,w)
    fields = []
    for known in (False,True):
        road = cells != ord("#")
        if known:
            road &= cells != ord("?")
        allowed = road[start]&road[end]&road[side1]&road[side2]
        result = np.full((len(sites),h*w),np.inf)
        for is_service,indices in ((False,sites[:1]),(True,sites[1:])):
            if not len(indices):
                continue
            mask = allowed & (start!=goal) & (end!=goal) if is_service else allowed
            graph = csr_matrix((np.ones(mask.sum(),np.uint8),(start[mask],end[mask])),shape=(h*w,h*w))
            lengths = shortest_path(graph,indices=indices,unweighted=True)
            if is_service:
                result[1:] = lengths
            else:
                result[0] = lengths[0]
        fields.append(result)
    return sites,fields[0],fields[1]


def surroundings(view):
    px,py = view.position
    h,w = len(view.memory),len(view.memory[0])
    cells = np.frombuffer("".join(view.memory).encode(),np.uint8).reshape(h,w)
    values = []
    for dx,dy in OFFSETS:
        col = []
        for span in (2,4,8):
            x,y = np.clip(px+dx*span,0,w-1),np.clip(py+dy*span,0,h-1)
            patch = cells[max(0,y-span//2):min(h,y+span//2+1),max(0,x-span//2):min(w,x+span//2+1)]
            col.extend(((patch==ord("?")).mean(),(patch==ord("#")).mean()))
        values.append(col)
    return np.asarray(values,np.float32)


N_FEATURES = 36+8+6+13+6


def public_moves(view,public):
    legal = np.array(["#" not in (view.window[1+dy][1+dx],view.window[1][1+dx],view.window[1+dy][1])
                      for dx,dy in OFFSETS],bool)
    if not legal.any():
        legal[0] = True
    pub = np.where(legal[public],public,np.flatnonzero(legal)[0])
    finish = np.flatnonzero((OFFSETS[:,0]==view.dx)&(OFFSETS[:,1]==view.dy)&legal)
    return pub,legal,int(finish[0]) if len(finish) else -1


class Costs(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEATURES,64),nn.SiLU(),nn.Linear(64,48),
                                 nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        return 1.35-x[...,44]+1.75*self.net(x).squeeze(-1).tanh()


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.service = ServiceNetwork().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(89003)
            self.costs = Costs()
            torch.random.default_generator.manual_seed(89007)
            self.physical = nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.physical[-1].weight)
        nn.init.zeros_(self.physical[-1].bias)
        self.register_buffer("threshold",torch.tensor(.60))

    def forward(self,x,prior):
        return (prior.clamp_min(1e-12).log()+self.physical(x).squeeze(-1)).masked_fill(prior<=0,-torch.inf)


class RoadEncoder:
    def __init__(self,source):
        self.service = Encoder(source)
        self.encode = lru_cache(maxsize=32)(self._encode)

    def _encode(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        features,rank,public,base,sites = self.service.encode(view)
        _,_,valid,all_sites,_,soft,observed = site_features(view)
        px,py = view.position
        h,w = len(view.memory),len(view.memory[0])
        goal = (py+view.dy)*w+px+view.dx
        pos = py*w+px
        xx,yy = px+OFFSETS[:,0],py+OFFSETS[:,1]
        public,legal,finish = public_moves(view,public)
        neighbor = np.clip(xx,0,w-1)+w*np.clip(yy,0,h-1)
        exact_sites,lower,upper = exact_bounds(view.memory,goal)
        assert np.array_equal(exact_sites,all_sites) and np.array_equal(all_sites[valid],sites)
        n = len(sites)
        low,high = lower[valid],upper[valid]
        def slope(field,cap):
            a,b = field[:,neighbor],field[:,pos,None]
            return np.clip(np.minimum(a,9999)-np.minimum(b,9999),-cap,cap)/cap
        def broad(a):
            return np.broadcast_to(a,(n,8))
        tx,ty = sites%w,sites//w
        last = -1 if view.last_move is None else MOVES.index(view.last_move)
        one = np.arange(8)
        first = [one==public[:,None],one==base,one==last,legal,OFFSETS[:,0],OFFSETS[:,1]]
        extra = [(tx-px)[:,None]/max(1,w-1),(ty-py)[:,None]/max(1,h-1),
                 np.sign(tx-px)[:,None]*OFFSETS[:,0],np.sign(ty-py)[:,None]*OFFSETS[:,1],
                 slope(low,2),slope(high,2),slope(soft[valid],4),slope(observed[valid],2),
                 np.isfinite(high[:,neighbor]),np.minimum(100,low[:,pos])[:,None]/100,
                 np.minimum(100,high[:,pos])[:,None]/100,np.isfinite(high[:,pos,None])&(high[:,pos,None]==low[:,pos,None]),
                 neighbor==sites[:,None]]
        x = np.concatenate((np.broadcast_to(features[:,None,:],(n,8,36)),
                            np.broadcast_to(np.eye(8),(n,8,8)),
                            np.stack([broad(v) for v in [*first,*extra]],-1),
                            np.broadcast_to(surroundings(view),(n,8,6))),-1).astype(np.float32)
        assert x.shape==(n,8,N_FEATURES)
        weight = torch.from_numpy(rank).softmax(-1).numpy()
        return x,public,base,sites,weight,legal,finish


def proposal(public,base,weight,legal,finish,chosen):
    reference = np.bincount(public,weight,minlength=8)
    votes = np.bincount(chosen,weight,minlength=8)
    base_vote = np.eye(8)[base]
    prior = .6*votes+.4*base_vote+.02*legal/legal.sum()
    prior = np.where(legal,prior,0.)
    if finish>=0:
        prior = np.eye(8)[finish]
    prior = (prior/prior.sum()).astype(np.float32)
    cols = (votes,reference,votes-reference,base_vote,legal,prior,np.full(8,weight.max()),
            np.full(8,np.square(weight).sum()),OFFSETS[:,0],OFFSETS[:,1])
    return np.column_stack((np.eye(8),*cols)).astype(np.float32),prior


class Actor:
    def __init__(self,model):
        self.model = model.eval()
        self.encoder = RoadEncoder(model.service)
        self.inputs = lru_cache(maxsize=64)(self._inputs)

    @torch.no_grad()
    def _inputs(self,view):
        x,pub,base,_,weights,legal,finish = self.encoder.encode(view)
        costs = self.model.costs(torch.from_numpy(x)).numpy()
        costs[:,~legal] = np.inf
        best = costs.argmin(1)
        rows = np.arange(len(pub))
        chosen = np.where(costs[rows,pub]-costs[rows,best]>float(self.model.threshold),best,pub)
        return proposal(pub,base,weights,legal,finish,chosen)

    @torch.no_grad()
    def __call__(self,view):
        x,prior = self.inputs(view)
        return MOVES[int(self.model(torch.from_numpy(x),torch.from_numpy(prior)).argmax())]


def load_policy(weights_path):
    model = Model()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Actor(model)
