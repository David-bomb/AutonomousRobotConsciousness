from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE),str(ROOT/"results/E-0018"),str(ROOT)]
from guard_base import PhysicalNet,GuardedPolicy
from policy import BlindView,MOVES,OFFSETS
from inference import WIDTH,legal_moves,posterior


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard = PhysicalNet().requires_grad_(False)
        self.behavior = nn.Sequential(nn.Linear(WIDTH,32),nn.Tanh(),nn.Linear(32,1))
        self.head = nn.Sequential(nn.Linear(6,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("temperature",torch.tensor(1.))

    def forward(self,f,p,m):
        return (p+3*self.head(f).squeeze(-1).tanh()).masked_fill(~m,-torch.inf)


def physical(base,cosine,expectation,legal):
    score = expectation*cosine
    score[base] += .45
    score[~legal] = -np.inf
    ties = np.flatnonzero(np.isclose(score,score.max(),rtol=0,atol=1e-8))
    return base if base in ties else int(ties[0])


class Policy:
    def __init__(self,model,mode="conditional"):
        self.model = model
        self.mode = mode
        self.guard = GuardedPolicy(model.guard)
        self.encode = lru_cache(maxsize=128)(self._encode)

    @torch.no_grad()
    def choose_likelihood(self,states,action):
        return (self.model.behavior(torch.from_numpy(states)).squeeze(-1)/self.model.temperature).softmax(-1)[:,action].numpy()

    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:
            raise TypeError("expected BlindView")
        base = MOVES.index(self.guard(v))
        mask = np.zeros(8,bool)
        mask[base] = True
        prior = np.zeros(8,np.float32)
        prior[base] = 1.
        feat = np.zeros((8,6),np.float32)
        fallback = (feat,prior,mask,base,None)
        if self.mode=="off" or v.last_move is None or not v.moved or max(abs(v.dx),abs(v.dy))<=1:
            return fallback
        ds = (v.fuel_distance,v.repair_distance)
        near = [(d,k) for k,d in enumerate(ds) if d is not None and 1<=d<=8]
        legal = legal_moves(v.memory,*v.position)
        if not near or legal.sum()<2:
            return fallback
        hypotheses = posterior(v,self.choose_likelihood)
        if hypotheses is None:
            return fallback
        d0 = min(near)[0]
        selected = [k for d,k in near if d==d0]
        masks,pairs,prob = hypotheses
        exp = (prob[:,:,2]-prob[:,:,0])[:,selected].mean(1)
        dx,dy = v.last_move.value
        cos = (OFFSETS@np.array([dx,dy]))/(np.linalg.norm(OFFSETS,axis=1)*np.hypot(dx,dy))
        actions = tuple(physical(base,cos,s,legal) for s in exp)
        choice = actions[self.mode=="conditional"]
        feat[:,0],feat[:,1],feat[:,2],feat[:,3] = cos,exp[1],cos*exp[1],exp[0]
        feat[base,4] = 1.
        feat[:,5] = d0/8
        prior[:] = 0.
        prior[choice] = 1.
        return feat,prior,legal,base,(masks,pairs,prob,actions)

    @torch.no_grad()
    def __call__(self,v):
        features,prior,mask,*_ = self.encode(v)
        if mask.sum()==1:
            return MOVES[int(mask.argmax())]
        device = next(self.model.head.parameters()).device
        args = [torch.as_tensor(z,device=device) for z in (features,prior,mask)]
        return MOVES[int(self.model(*args).argmax().item())]


def load_policy(weights_path):
    model = Model()
    model.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(model.eval())
