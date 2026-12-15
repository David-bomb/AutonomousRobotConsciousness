"""An autonomous eight-action student. Only the current BlindView is a policy input."""
from functools import lru_cache
import hashlib,importlib.util,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
G=ROOT/"results/E-0021/conditional"
Z=ROOT/"results/E-0032"
GWEIGHTS=G/"runs/dagger-frozen.pt"
ZWEIGHTS=Z/"runs/Z01T/update-3000.pt"
sys.path[:0]=[str(G/"guarded"),str(ROOT/"results/E-0018"),str(ROOT)]
from policy import MOVES,OFFSETS,BlindView

def load_source(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj);return obj

guard=load_source("e42_g05",G/"guarded/policy_impl.py")
spatial=load_source("e42_z32",Z/"policy_impl.py")
DIM=166
@lru_cache(maxsize=1)
def frozen():
    torch.set_num_threads(1)
    for p,want in ((GWEIGHTS,"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"),
                   (ZWEIGHTS,"dd8d2a570ca69211db5b1661b45f34e4c47ee01b150ff512f55b1ee01a8aaccc")):
        if hashlib.sha256(p.read_bytes()).hexdigest()!=want:raise ValueError(p)
    g=guard.load_policy(GWEIGHTS).net.eval()
    z=spatial.Network();z.load_state_dict(torch.load(ZWEIGHTS,map_location="cpu",weights_only=True))
    return g,z.layout.eval()

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(DIM,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,x,prior,mask):
        residual=6*(self.head(x).squeeze(-1)/6).tanh()
        return (prior+residual).masked_fill(~mask,-1e5)

def legal(v):
    mask=np.array(["#" not in (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1])
                   for dx,dy in OFFSETS])
    if not mask.any():mask[0]=True
    return mask

def reveals(v):
    x,y=v.position;w=len(v.memory[0]);h=len(v.memory)
    return np.array([sum(row[max(0,x+dx-1):min(w,x+dx+2)].count("?")
                     for row in v.memory[max(0,y+dy-1):min(h,y+dy+2)]) for dx,dy in OFFSETS])

class Policy:
    def __init__(self,model):
        self.model=model.eval()
        g,self.z=frozen();self.base=guard.GuardedPolicy(g)
        self.map=lru_cache(maxsize=2)(self._map)
        self.inputs=lru_cache(maxsize=96)(self._inputs)
        self.scores=lru_cache(maxsize=96)(self._scores)

    @torch.inference_mode()
    def _map(self,memory,goal):
        pixels=spatial.image(spatial.board(memory,goal))
        geo,pool=self.z.embed(torch.from_numpy(pixels[None]))
        return geo[0].permute(1,2,0).numpy(),pool[0].numpy()

    @torch.inference_mode()
    def _inputs(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        route,b,_,target=self.base.inputs(v)
        raw=self.base.net(torch.from_numpy(route),torch.from_numpy(b)).numpy()
        p=raw.argmax();prior=(raw-raw[p]).clip(-5,0).astype(np.float32)
        mask=legal(v);prior[~mask]=-1e5
        x,y=v.position;h=len(v.memory);w=len(v.memory[0]);gx,gy=x+v.dx,y+v.dy
        emb,pool=self.map(v.memory,(gx,gy))
        nx=(x+OFFSETS[:,0]).clip(0,w-1);ny=(y+OFFSETS[:,1]).clip(0,h-1)
        feat=np.empty((8,DIM),np.float32)
        feat[:,:58]=route;feat[:,58:98]=emb[y,x];feat[:,98:138]=emb[ny,nx]-emb[y,x]
        feat[:,138:154]=pool
        vals=np.asarray([-1 if val is None else val for val in (v.fuel_distance,v.repair_distance)])
        feat[:,154:156]=np.minimum(2,vals/50.);feat[:,156:158]=vals>=0
        feat[:,158]=reveals(v)/5;feat[:,159]=prior.clip(-5,0)/5
        feat[:,160]=b>-999;feat[:,161]=OFFSETS@np.array([v.dx,v.dy])/max(1,abs(v.dx)+abs(v.dy))
        tx,ty=target%w,target//w
        feat[:,162]=max(abs(tx-x),abs(ty-y))-np.maximum(abs(tx-nx),abs(ty-ny))
        feat[:,163]=float(v.memory[ty][tx]=="F");feat[:,164]=float(v.memory[ty][tx]=="R")
        feat[:,165]=mask.mean()
        return feat,prior,mask

    @torch.inference_mode()
    def _scores(self,v):
        return self.model(*(torch.from_numpy(a) for a in self.inputs(v))).numpy()

    def __call__(self,v):return MOVES[int(self.scores(v).argmax())]

def load_policy(weights_path):
    torch.set_num_threads(1);m=Model()
    m.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(m)
