"""Score the risk that the next move makes both the exit and a needed service unreachable."""
import ctypes as ct
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from composed import late_scores
from fuel_walk_policy import inputs, weights
from global_atlas import HERE, parent
from maze.grid import destination
from maze.interface import Move
from walk_grammar import augmented, effects, ranker

MOVES = tuple(Move)


@lru_cache(1)
def library():
    fn = ct.CDLL(str(HERE/"exit_costs.dll")).exit_costs
    fn.argtypes = [ct.c_char_p]+[ct.c_int]*4+[np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")]
    fn.restype = ct.c_int
    return fn


@lru_cache(2048)
def routes(memory, position, goal):
    w = len(memory[0])
    field = np.empty((8,7), np.float64)
    assert library()("".join(memory).encode(),w,len(memory),position[0]+w*position[1],
                     goal[0]+w*goal[1],field)==1
    return field


def active(v):
    return (0<v.fuel_distance<=100 and
            min(v.fuel-v.fuel_distance, 2*v.health-v.repair_distance)<=2)


def logits(x, fit):
    coef, mean, scale = fit
    return np.clip((x-mean)/scale,-8,8) @ coef[:-1]+coef[-1]


def features(v, pair, original, grammar, own):
    x,y = v.position
    costs = routes(v.memory,v.position,(x+v.dx,y+v.dy))
    legal = np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    f, h = v.fuel-1, 2*v.health-1
    rank = np.column_stack((logits(original,weights()),logits(augmented(grammar,original),ranker()))).clip(-12,12)/4
    fgap = (costs-f).clip(-35,35)/12
    hgap = (costs-h).clip(-35,35)/12
    slack = v.fuel-v.fuel_distance
    rslack = 2*v.health-v.repair_distance
    ds = (v.fuel_distance,v.repair_distance)
    change = [0 if old is None else old-new for old,new in zip(pair,ds)]
    cells = np.array([v.window[1+m.value[1]][1+m.value[0]] for m in MOVES])
    normalized_dist = (costs-costs[:,[0]]).clip(0,50)/16
    scalars = np.array([np.clip(slack,-8,8)/3,np.clip(rslack,-25,25)/10,
                        v.fuel/50,v.health/50,ds[0]/35,ds[1]/35,*change,
                        sum(row.count("?") for row in v.memory)/(len(v.memory)*len(v.memory[0])),
                        min(len(v.memory),len(v.memory[0]))/30,max(abs(v.dx),abs(v.dy))/25,
                        float(slack<=0),float(slack==1)])
    # Exit and service insufficiency must coincide. Costs and direction evidence alone estimate the two sides.
    interaction = np.column_stack([fgap[:,k]*rank[:,1] for k in (0,2,3,4,6)])
    values = np.column_stack((fgap,hgap,normalized_dist,rank,original[:,:4],grammar,
                              original[:,12:17],interaction, np.arange(8)==own,
                              cells=="F",cells=="R",cells=="B",np.tile(scalars,(8,1))))
    return values.astype(np.float32), legal


@lru_cache(2048)
def public(v, pair):
    q = parent().adjust(v,pair)
    return features(v,pair,inputs(v,pair)[0],effects(v,pair),int(q.argmax()))


class Risk(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width,64),nn.LayerNorm(64),nn.SiLU(),
                                 nn.Linear(64,32),nn.SiLU(),nn.Linear(32,6))

    def forward(self, x):
        return self.net(x)


@lru_cache(1)
def model():
    obj=torch.load(HERE/"budget-risk.pt",map_location="cpu",weights_only=True)
    net=Risk(len(obj["center"]))
    net.load_state_dict(obj["state"])
    return net.eval().requires_grad_(False), obj["center"], obj["scale"]


@lru_cache(2048)
@torch.inference_mode()
def probabilities(v,pair):
    x,legal=public(v,pair);net,center,scale=model()
    return net(((torch.from_numpy(x)-center)/scale).clamp(-8,8)).sigmoid().numpy(), legal


def options():
    return [(0,0.,0.)]+[(mode,threshold,margin) for mode in (1,2,3) for threshold,margin
                         in ((.15,.07),(.30,.12),(.50,.16),(.65,.22))]


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,threshold,margin=params
    if not mode or not active(v):return q,late
    z,legal=probabilities(v,pair)
    if legal.sum()<2:return q,late
    own=int(q.argmax())
    joint=1-(1-z[:,1]*z[:,2])*(1-z[:,3]*z[:,4])
    risk=z[:,0] if mode==1 else joint if mode==2 else (z[:,0]+joint)/2
    good=legal & (q>-1.e5)
    prior=np.clip((q-q[own])/max(.5,q[good].std()),-4,0)
    value=-risk + .04*prior
    best=int(np.where(legal,value,-1.e6).argmax())
    if risk[own]<threshold or value[best]-value[own]<margin:return q,late
    return np.where(legal,value,-1.e6),late
