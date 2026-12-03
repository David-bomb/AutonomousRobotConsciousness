"""Eight direct physical-action value scores from observation and previous F/R."""
from dataclasses import replace
from functools import lru_cache
from importlib import import_module
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("DIPLOM_ROOT", "C:/Users/David/University/Diplom")).resolve()
sys.path[:0] = [str(ROOT), str(HERE.parent/"departure")]
import numpy as np
import torch
from torch import nn
from maze.grid import destination
from maze.interface import Move
from departure_v2 import load as departure

CAUT = import_module("results.E-0016.prev-two.cautious_policy")
GEO = import_module("results.E-0016.policy")
MOVES = tuple(Move)
MODEL = ROOT/"results/verification-rl80/wave3-conservative/model.pt"

@lru_cache(maxsize=1)
def base():
    return CAUT.load(MODEL.read_bytes())

def ratio(score, legal):
    score = np.asarray(score, dtype=np.float64)
    return np.clip((score-score[legal].max()) / max(0.8, min(4., float(score[legal].std()))), -6., 0.)

@lru_cache(maxsize=1024)
def viable(v,hist):
    """Necessary action constraints with unknown terrain treated as entirely open."""
    pos=v.position
    _,g=GEO.geometry(v.memory,pos,(pos[0]+v.dx,pos[1]+v.dy))
    lower=g[:,:15].reshape(8,5,3)[:,:,1].copy()
    # geometry excludes a revisit to the current cell. Add the best lower bound
    # on any path whose first action is subsequently undone (possibly many steps later).
    goal=np.minimum(lower[:,0],2+lower[:,0].min())
    site_lb=[]
    prior=pos
    if v.moved:
        prior=(pos[0]-v.last_move.value[0],pos[1]-v.last_move.value[1])
    for t,d in enumerate((v.fuel_distance,v.repair_distance)):
        nearest=np.minimum(lower[:,1+2*t:3+2*t].min(1),2+d)
        nearest=np.maximum(nearest,d)
        if hist[t] is not None:
            for a,move in enumerate(MOVES):
                q=(pos[0]+move.value[0],pos[1]+move.value[1])
                hop=0 if q==prior else 2
                if hop:
                    for step in MOVES:
                        if destination(v.memory,prior,step)==q:
                            hop=1
                            break
                nearest[a]=max(nearest[a],1+hist[t]-hop)
        site_lb.append(nearest)
    # A first action can be feasible only if each resource lasts until its own
    # refresh or the goal. Twice health is the maximum number of further steps.
    return ((np.minimum(goal,site_lb[0])<=v.fuel) &
            (np.minimum(goal,site_lb[1])<=2*v.health))

@lru_cache(maxsize=512)
def lattice(memory):
    # The sparse completion is an explicit, fallible prior on unseen walls.
    return tuple("".join("#" if c=="?" and (y in (0,len(memory)-1) or x in (0,len(row)-1)
                                                or (x%2==0 and y%2==0)) else c
                         for x,c in enumerate(row)) for y,row in enumerate(memory))

@lru_cache(maxsize=768)
def features(v, hist, own):
    original = CAUT.base_parts(base().early, v, hist)
    q, legal, signs, _ = original
    physical = replace(v, health=min(100, 2*v.health))
    alt_q, _, alt_sign, _ = CAUT.base_parts(base().early, physical, hist)
    cols = []
    def field(x):
        cols.append(np.broadcast_to(x, (8,)).astype(np.float32))
    idx = np.arange(8)
    field(idx==own)
    field(ratio(q, legal))
    field(ratio(alt_q, legal))
    field(idx==q.argmax())
    field(idx==alt_q.argmax())
    field((idx==alt_q.argmax()) & (alt_q.argmax()!=own))
    x,y = v.position
    ds = (v.fuel_distance,v.repair_distance)
    stock = (v.fuel, 2*v.health)
    slacks = (stock[0]-ds[0], stock[1]-ds[1])
    urgent = int(slacks[1]<slacks[0])
    mem = lattice(v.memory)
    opt = replace(v, memory=mem)
    old = np.zeros((8,2)) if v.last_move is None else np.tile(v.last_move.value, (8,1))
    dxy = GEO.XY
    for t in (0,1):
        d = ds[t]
        slack = slacks[t]
        field(d/50)
        field(stock[t]/100)
        field(np.clip(slack/12,-2,3))
        field(1/(1+max(0,slack)))
        field(urgent==t)
        field(hist[t] is not None)
        field(0 if hist[t] is None else d-hist[t])
        field(signs[:,t,0])
        field(alt_sign[:,t,0])
        field(alt_sign[:,t,0] * (urgent==t))
        field(alt_sign[:,t,0] / (1+max(0,slack)/3))
    for gv in (v,opt):
        raw = CAUT.evidence(gv,hist)
        sites, g = GEO.geometry(gv.memory,(x,y),(x+v.dx,y+v.dy))
        paths = g[:,:15].reshape(8,5,3)
        for t in (0,1):
            d = ds[t]
            slack = slacks[t]
            ev = raw[:,t,:]
            for j in (0,1,4,6,9,11,13,15):
                val = ev[:,j] if j in (0,1,15) else ev[:,j] / max(.00001,ev[legal,j].sum())
                field(val)
                if j in (0,1,11,13):
                    field(val * (urgent==t))
                    field(val / (1+max(0,slack)/3))
            distances = paths[:,1+2*t:3+2*t,:].min(1)
            for k in (0,1,2):
                p=distances[:,k]
                field(np.clip((p-p[legal].min())/6,0,3))
                field(np.clip((p-d)/8,-2,3))
            field(distances[:,0]==d)
        for target in (0,):
            for k in (0,1,2):
                p=paths[:,target,k]
                field(np.clip((p-p[legal].min())/6,0,3))
                field(np.clip((p-min(stock))/10,-2,3))
        field(np.minimum(g[:,15],20)/10)
        field(np.log1p(g[:,16])/5)
    field((dxy==old).all(1))
    field((dxy==-old).all(1))
    field((old*dxy).sum(1)/2)
    field(legal.sum()/8)
    field(min(stock)/100)
    field(v.last_move is None)
    X = np.stack(cols,1)
    X[~legal]=0
    return X, legal

class Head(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.utility = nn.Linear(dim,1)
        self.mlp = (nn.Sequential(nn.Linear(dim,hidden),nn.Tanh(),nn.Linear(hidden,1)) if hidden else None)
    def forward(self, x):
        q = self.utility(x)
        if self.mlp is not None:
            q = q + self.mlp(x)
        return q.squeeze(-1)

def load_head(cfg):
    path, _, threshold = cfg.partition("@")
    pack=torch.load(HERE/path, map_location="cpu", weights_only=True)
    head=Head(pack["dim"],pack["hidden"])
    head.load_state_dict(pack["state"])
    head.requires_grad_(False).eval()
    safe=threshold=="safe"
    return head,(0 if safe else float(threshold or pack["threshold"])),safe

@lru_cache(maxsize=48)
def make_override(cfg):
    if cfg.partition("@")[0].endswith(".post"):
        from post_policy import head as post_head
        fn=post_head(cfg)
        return lambda v,hist,own:int(fn(v,hist,own).argmax())
    if cfg.partition("@")[0].endswith(".json"):
        from structured import make_override as structured_override
        return structured_override(cfg)
    head,threshold,safe = load_head(cfg)
    @torch.inference_mode()
    def choose(v,hist,own):
        possible=viable(v,hist) if safe else None
        if safe and possible[own]:
            return own
        x,legal=features(v,hist,own)
        q=head(torch.from_numpy(x)).numpy()
        q[~legal] = -1.e9
        if safe:
            if not (possible&legal).any():
                return own
            q[~possible] = -1.e9
        q[own] += threshold
        return int(q.argmax())
    return choose

class Policy:
    def __init__(self, cfg):
        self.head,self.threshold,self.safe = load_head(cfg)
        self.departure=departure()
    @torch.inference_mode()
    def decide(self,v,hist=(None,None)):
        scores=self.departure.decide(v,hist)
        if scores is not None:
            return scores
        model=base()
        model.previous=hist
        own=MOVES.index(model.choose(v))
        x,legal=features(v,hist,own)
        scores=self.head(torch.from_numpy(x)).numpy()
        scores[~legal] = -1.e9
        if self.safe:
            possible=viable(v,hist)
            if possible[own] or not (possible&legal).any():
                scores[own] = scores.max()+1.
                return scores
            scores[~possible] = -1.e9
        scores[own] += self.threshold
        return scores

def load(config):
    if config.partition("@")[0].endswith(".post"):
        from post_policy import head as posterior_head
        from structured import Policy as StructuredPolicy
        return StructuredPolicy(config,posterior_head)
    if config.partition("@")[0].endswith(".json"):
        from structured import Policy as StructuredPolicy
        return StructuredPolicy(config)
    return Policy(config)
