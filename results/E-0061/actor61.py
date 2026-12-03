"""Новый актор E61. Единственный вход на ходу — текущий девятипольный BlindView."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "results/E-0018"), str(ROOT)]
from policy import BlindView, MOVES, OFFSETS, edges

ACT_DIM, SITE_DIM = 23, 19


class Geometry:
    """Lengths depend only on the current remembered cells, position, window and public readings."""
    def __init__(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected current BlindView")
        self.v = view
        self.h, self.w = len(view.memory), len(view.memory[0])
        self.x, self.y = view.position
        self.cells = np.frombuffer("".join(view.memory).encode("ascii"),np.uint8)
        self.goal = (self.y + view.dy)*self.w + self.x + view.dx
        self.pos = self.y*self.w + self.x
        self.unknown = self.cells==ord("?")
        wall = self.cells==ord("#")
        self.legal = np.array(["#" not in (view.window[1+dy][1+dx],view.window[1][1+dx],view.window[1+dy][1])
                               for dx,dy in OFFSETS])
        self.ids = np.flatnonzero(self.legal)
        self.no_exit = len(self.ids)==0
        if self.no_exit:
            self.legal[0]=True
            self.ids=np.array([0])
        self.neighbors=self.pos+OFFSETS[self.ids,0]+self.w*OFFSETS[self.ids,1]
        if self.no_exit:
            self.neighbors[:]=self.pos
        s,t,a,b=edges(self.h,self.w)
        keep=~(wall[s]|wall[t]|wall[a]|wall[b])
        s,t,a,b=(z[keep] for z in (s,t,a,b))
        cut=(s!=self.pos)&(t!=self.pos)
        known=~(self.unknown[s]|self.unknown[t]|self.unknown[a]|self.unknown[b])
        c=1.+.6*self.unknown
        self.known_fraction=1.-self.unknown.mean()

        def graph(mask):
            return csr_matrix((c[t[mask]],(s[mask],t[mask])),shape=(len(wall),len(wall)))
        field=graph(np.ones(len(t),bool))
        self.lengths = [dijkstra(field,indices=self.neighbors)+c[self.neighbors,None],
                        dijkstra(graph(cut),indices=self.neighbors)+c[self.neighbors,None],
                        dijkstra(graph(cut&known),indices=self.neighbors,unweighted=True)+1.]
        self.lengths = [np.minimum(9999.,z) for z in self.lengths]
        self.to_B=np.minimum(9999.,dijkstra(field.T.tocsr(),indices=self.goal,directed=True))
        self.reveal=np.array([sum(row[max(0,self.x+dx-1):self.x+dx+2].count("?")
                           for row in view.memory[max(0,self.y+dy-1):self.y+dy+2])/9.
                           for dx,dy in OFFSETS[self.ids]])
        self.reverse=np.array([bool(view.moved and view.last_move and view.last_move.value==(-dx,-dy))
                              for dx,dy in OFFSETS[self.ids]])

    def query(self,targets):
        targets=np.asarray(targets,dtype=int)
        dx=(targets%self.w-self.x)[:,None]
        dy=(targets//self.w-self.y)[:,None]
        ax,ay=OFFSETS[self.ids].T
        radius=np.maximum(abs(dx),abs(dy))
        pred,cut,known=[z[:,targets].T for z in self.lengths]
        best=pred.min(1,keepdims=True)
        gap=pred-best
        def log(v):return np.log1p(np.clip(v,0,200))/5
        rf,rr=self.v.fuel_distance,self.v.repair_distance
        cols=[
            np.clip(gap,0,6), log(pred),log(cut),log(known),
            np.clip(cut-pred,0,25)/8,np.clip(known-pred,0,40)/15,
            known<9999.,cut<9999.,log(best),log(radius),
            dx/max(1,self.w),dy/max(1,self.h),
            (dx*ax+dy*ay)/np.maximum(1.,np.sqrt((dx*dx+dy*dy)*(ax*ax+ay*ay))),
            np.maximum(abs(dx-ax),abs(dy-ay))-radius,
            ax*ay!=0,self.reverse,self.reveal,self.unknown[targets,None],
            self.known_fraction,log(rf) if rf is not None else -1.,
            log(rr) if rr is not None else -1.,len(self.ids)/8,
            np.clip(cut-cut.min(1,keepdims=True),0,8)/4]
        out=np.zeros((len(targets),8,ACT_DIM),np.float32)
        out[:,self.ids,:]=np.stack(np.broadcast_arrays(*cols),axis=-1)
        return out

    def public(self):
        sites=np.r_[self.goal,np.flatnonzero((self.cells==ord("F"))|(self.cells==ord("R")))]
        sites=np.unique(sites[sites!=self.pos]) if self.goal!=self.pos else np.array([self.goal])
        sites=np.r_[self.goal,sites[sites!=self.goal]]
        x,y=sites%self.w,sites//self.w
        v=self.v
        d=self.lengths[0][:,sites].min(0)
        known=self.lengths[2][:,sites].min(0)
        tail=self.to_B[sites]
        extra=np.clip(d+tail-d[0],0,160)
        service=sites!=self.goal
        covered=[all("?" not in row[max(0,int(i)-1):int(i)+2] for row in
                       v.memory[max(0,int(j)-1):int(j)+2]) for i,j in zip(x,y)]
        def scaled(z):return np.log1p(np.minimum(200,z))/5
        fd=v.fuel_distance
        rd=v.repair_distance
        f=(self.cells[sites]==ord("F"))&service
        r=(self.cells[sites]==ord("R"))&service
        cols=[~service,f,r,scaled(d),scaled(tail),scaled(d[0]),scaled(extra),
              scaled(known),known<9999.,np.asarray(covered),self.known_fraction,
              scaled(fd) if fd is not None else -1.,scaled(rd) if rd is not None else -1.,
              np.log1p(f.sum())/3.,np.log1p(r.sum())/3.,
              (x-self.x)/self.w,(y-self.y)/self.h,
              np.clip(d-(fd if fd is not None else 0),-40,40)/40,
              np.clip(d-(rd if rd is not None else 0),-40,40)/40]
        context=np.stack(np.broadcast_arrays(*cols),axis=-1).astype(np.float32)
        bias=(-.09*extra-.8*service).astype(np.float32)
        return sites,self.query(sites),context,bias,self.legal


def mlp(d,h,k):
    model=nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,k),nn.SiLU(),nn.Linear(k,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.reach=mlp(ACT_DIM,64,32)
        self.priority=mlp(SITE_DIM,32,16)

    def scores(self,features):
        return self.reach(features.float()).squeeze(-1) - 1.6*features[...,0].float()

    def forward(self,action_features,site_features,bias,legal,valid_sites):
        turns=self.scores(action_features).masked_fill(~legal[:,None,:],-1e4)
        sites=(self.priority(site_features.float()).squeeze(-1)+bias.float()).masked_fill(~valid_sites,-1e4)
        physical=torch.logsumexp(turns.log_softmax(-1)+sites.log_softmax(-1)[:,:,None],dim=1)
        return physical,sites


def pack(entries,device):
    n=len(entries)
    size=max(len(e[0]) for e in entries)
    a=np.zeros((n,size,8,ACT_DIM),np.float32)
    s=np.zeros((n,size,SITE_DIM),np.float32)
    b=np.zeros((n,size),np.float32)
    valid=np.zeros((n,size),bool)
    legal=np.stack([e[3] for e in entries])
    for i,(act,sites,bias,_) in enumerate(entries):
        k=len(act)
        a[i,:k],s[i,:k],b[i,:k],valid[i,:k]=act,sites,bias,True
    return tuple(torch.as_tensor(z,device=device) for z in (a,s,b,legal,valid))


class Policy:
    def __init__(self,net):
        self.net=net.cpu().eval()
        self.calculate=lru_cache(maxsize=256)(self._calculate)

    @torch.inference_mode()
    def _calculate(self,v):
        _,*data=Geometry(v).public()
        p=self.net(*pack([data],"cpu"))[0][0]
        return data,p.numpy()

    def __call__(self,v):
        return MOVES[int(self.calculate(v)[1].argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    net=Actor()
    net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(net)
