"""BlindView-only family probabilities and selection between frozen physical moves."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location("e0021_wall_specialist",HERE.parent/"barriers/policy_impl.py")
h=importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
MOVES,BlindView=h.MOVES,h.BlindView
FAMILIES=("baffles","caverns","chambers","estuaries","hubs","islands","mazes","rings","terraces","trees")


def motif_lookup():
    powers=2**np.arange(9).reshape(3,3)
    representatives=[]
    for number in range(512):
        shape=(number & powers)>0
        reps=[int((np.rot90(a,k)*powers).sum()) for a in (shape,shape[:,::-1]) for k in range(4)]
        representatives.append(min(reps))
    return np.unique(representatives,return_inverse=True)[1],powers


PATTERN,POWERS=motif_lookup()
MOTIFS=int(PATTERN.max()+1)


def axis_stats(road,wall,markers):
    known=road | wall
    feats=[]
    for k in (2,3,5,8,12):
        if road.shape[1]<k:
            feats.extend([0.]*4)
            continue
        def sums(a):
            padded=np.pad(np.cumsum(a,axis=1,dtype=np.int32),((0,0),(1,0)))
            return padded[:,k:]-padded[:,:-k]
        count=sums(known)==k
        r=sums(road)
        total=float(count.sum())
        feats.extend([np.log1p(total)/7,((r==k)&count).sum()/max(1,total),
                      ((r==0)&count).sum()/max(1,total),
                      ((r==1)&count).sum()/max(1,total)])
    for plane in (markers,road,wall):
        hits=plane.sum(axis=1)
        n=hits.sum()
        feats.extend((hits.max()/max(1,n),(hits*(hits-1)).sum()/max(1,n*(n-1)),
                      np.count_nonzero(hits)/max(1,len(hits))))
    return np.asarray(feats,np.float32)


def geometry_features(memory,goal):
    rows,cols=len(memory),len(memory[0])
    cells=np.frombuffer("".join(memory).encode("ascii"),np.uint8).reshape(rows,cols)
    wall=cells==ord("#")
    known=cells!=ord("?")
    known=known.copy()
    known.ravel()[goal]=True
    road=known & ~wall
    markers=(cells==ord("F")) | (cells==ord("R")) | (cells==ord("B"))
    markers.ravel()[goal]=True
    patch=ndimage.correlate(known.astype(np.int16),np.ones((3,3),np.int16),mode="constant")
    code=ndimage.correlate(road.astype(np.int16),POWERS,mode="constant")
    feats=[]
    for valid in (patch==9,(patch>=5)&(patch<9)):
        counts=np.bincount(PATTERN[code[valid]],minlength=MOTIFS)
        feats.extend(np.sqrt(counts/max(1,counts.sum())))
        feats.append(np.log1p(counts.sum())/7)
    a=axis_stats(road,wall,markers)
    b=axis_stats(road.T,wall.T,markers.T)
    feats.extend(np.minimum(a,b))
    feats.extend(np.maximum(a,b))
    feats.extend((known.mean(),road.sum()/max(1,known.sum()),np.log1p(known.sum())/7,
                  markers.sum()/max(1,known.sum())))
    return np.asarray(feats,np.float32)


DIM=2*(MOTIFS+1)+2*(5*4+9)+4


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert=h.Network()
        self.family=nn.Sequential(nn.Linear(DIM,128),nn.ReLU(),nn.Dropout(.08),
                                  nn.Linear(128,64),nn.ReLU(),nn.Dropout(.08),nn.Linear(64,10))
        self.select=nn.Sequential(nn.Linear(9,12),nn.Tanh(),nn.Linear(12,1))
        nn.init.zeros_(self.family[-1].weight)
        nn.init.zeros_(self.family[-1].bias)
        nn.init.zeros_(self.select[-1].weight)
        nn.init.constant_(self.select[-1].bias,.08)
        self.register_buffer("center",torch.zeros(DIM))
        self.register_buffer("scale",torch.ones(DIM))
        self.register_buffer("temperature",torch.tensor(1.))
        self.register_buffer("threshold",torch.tensor(.7))

    def family_logits(self,x):
        return self.family(((x-self.center)/self.scale).clamp(-8,8))


class Policy:
    def __init__(self,model):
        self.model=model
        self.base=h.Policy(model.expert,"off")
        self.special=h.Policy(model.expert)
        self.special.encoder=self.base.encoder
        self.probabilities=lru_cache(maxsize=96)(self._probabilities)
        self.threshold=float(model.threshold)
        self.selector_device=next(model.select.parameters()).device

    @torch.inference_mode()
    def _probabilities(self,memory,goal):
        values=geometry_features(memory,goal)
        logits=self.model.family_logits(torch.from_numpy(values))
        probs=(logits/self.model.temperature).softmax(-1).numpy()
        return probs

    def probs(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x,y=view.position
        goal=(y+view.dy)*len(view.memory[0])+x+view.dx
        return self.probabilities(view.memory,goal)

    def predict_family(self,view):
        return {k:float(p) for k,p in zip(FAMILIES,self.probs(view))}

    @torch.inference_mode()
    def proposals(self,view,pr):
        b,features,rule,style,kind,old=self.special.inputs(view)
        logits=self.special.logits((b,features,rule)).numpy()
        candidate=int(logits.argmax())
        other_max=np.max(pr[1:])
        selector=np.asarray((pr[0],pr[0]-other_max,
                    -np.sum(pr*np.log(np.maximum(1e-8,pr)))/np.log(10),
                    features[candidate,9],float(style==1),float(kind!=0),
                    np.clip((logits[candidate]-logits[old])/4,0,2),
                    np.clip((b[old]-b[candidate])/4,0,2),features[candidate,4]),np.float32)
        return old,candidate,selector

    @torch.inference_mode()
    def __call__(self,view):
        pr=self.probs(view)
        if pr[0]<self.threshold:
            return MOVES[self.base.inputs(view)[-1]]
        old,alternative,x=self.proposals(view,pr)
        use=float(self.model.select(torch.from_numpy(x).to(self.selector_device)).item())>0
        return MOVES[alternative if use else old]


def load_policy(weights_path):
    torch.set_num_threads(1)
    model=Model()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(model.eval())


def load_family_predictor(weights_path):
    return load_policy(weights_path).predict_family

