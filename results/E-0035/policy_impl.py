"""A terminal-cost field for a specific visible address. No episode-private registers."""
import ctypes
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
Z=ROOT/"results/E-0032"
L=ROOT/"results/E-0021/learned-frontier"
I02=ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt"
ZWEIGHTS=Z/"runs/Z01T/update-3000.pt"
sys.path[:0]=[str(Z),str(ROOT/"results/E-0018"),str(ROOT)]
from policy import MOVES,OFFSETS,BlindView,edges
from route_base import RouteEncoder,Network as Planner
spec=importlib.util.spec_from_file_location("e35_spatial",Z/"policy_impl.py")
spatial=importlib.util.module_from_spec(spec);spec.loader.exec_module(spatial)
native=ctypes.CDLL(str(L/"learned.dll")).lf_pairs
i32=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
f32=np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
native.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int,i32,ctypes.c_int,i32,ctypes.c_int,f32]
native.restype=None
PAIR=183
TIE=52
INF=1e7

@lru_cache(maxsize=1)
def fixed():
    torch.set_num_threads(1)
    for p,want in ((ZWEIGHTS,"dd8d2a570ca69211db5b1661b45f34e4c47ee01b150ff512f55b1ee01a8aaccc"),
                   (I02,"2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695")):
        if hashlib.sha256(p.read_bytes()).hexdigest()!=want:raise ValueError(p)
    net=spatial.Network();net.load_state_dict(torch.load(ZWEIGHTS,map_location="cpu",weights_only=True))
    route=Planner();route.load_state_dict(torch.load(I02,map_location="cpu",weights_only=True))
    return net.layout.eval(),route.eval()

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.price=nn.Sequential(nn.Linear(PAIR-3,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
        self.tie=nn.Sequential(nn.Linear(TIE,24),nn.Tanh(),nn.Linear(24,1))
        for layer in (self.price[-1],self.tie[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def cost(self,pair):
        scale=self.price(pair[...,3:]).squeeze(-1).clamp(-1.5,2.5).exp()
        value=torch.minimum(pair[...,2],torch.maximum(pair[...,0],(1+pair[...,1])*scale-1))
        return torch.where(pair[...,2]==pair[...,0],pair[...,0],value)

    def forward(self,pair,prefix,tie,mask,softgrad=False):
        price=self.cost(pair)
        paths=prefix+price[...,None,None,:]
        h=paths.amin(-1)
        if softgrad:
            soft=-(-paths).logsumexp(-1)
            h=h.detach()+(soft-soft.detach())
        bias=.35*(tie[...,0]+self.tie(tie).squeeze(-1)).tanh()
        onward=h[...,1:]
        gap=onward-onward.masked_fill(~mask,INF).amin(-1,keepdim=True)
        return (-4*gap+bias).masked_fill(~mask,-1e5),h

def known_graph(road):
    h,w=road.shape
    s,e,c1,c2=edges(h,w);rr=road.ravel()
    allow=rr[s]&rr[e]&rr[c1]&rr[c2]
    return csr_matrix((np.ones(int(allow.sum()),np.uint8),(s[allow],e[allow])),shape=(w*h,w*h))

class Snapshot:
    @torch.inference_mode()
    def __init__(self,b):
        self.b=b;self.h,self.w=b.shape
        self.net=fixed()[0]
        self.embedding,self.pool=self.net.embed(torch.from_numpy(spatial.image(b)[None]))
        self.emb=self.embedding[0].permute(1,2,0).reshape(-1,40).numpy()
        self.goal=int(np.flatnonzero(b.ravel()==6)[0])
        self.targets=np.r_[self.goal,np.flatnonzero(b.ravel()==4),np.flatnonzero(b.ravel()==5)].astype(np.int32)
        self.kinds=np.r_[0,np.ones((b==4).sum(),int),2*np.ones((b==5).sum(),int)]
        road=b>=3
        self.front=np.flatnonzero((ndimage.maximum_filter((b==1).astype(np.uint8),size=3,mode="constant")!=0)&road).astype(np.int32)
        self.all_sources=np.r_[self.front,self.targets].astype(np.int32)
        graph=known_graph(road)
        self.dist=np.minimum(INF,dijkstra(graph,indices=self.all_sources,unweighted=True)).astype(np.float32)
        text=np.array([0,ord("?"),ord("#"),ord("."),ord("F"),ord("R"),ord("B")],np.uint8)[b].tobytes()
        self.geom=np.empty((len(self.all_sources),len(self.targets),84),np.float32)
        native(text,self.w,self.h,self.all_sources,len(self.all_sources),self.targets,len(self.targets),self.geom)
        self.xy=np.mgrid[:self.h,:self.w][::-1].reshape(2,-1).T
        self.front_bits=ndimage.convolve((b==1).astype(np.uint8),np.ones((3,3),np.uint8),mode="constant").ravel()

    def query(self,k,centers,readings,mode="full"):
        centers=np.asarray(centers,np.int32);n=len(centers);indices=np.r_[np.arange(len(self.front)),len(self.front)+k]
        src=self.all_sources[indices];t=self.targets[k];kind=self.kinds[k]
        pair=np.empty((len(indices),PAIR),np.float32)
        pair[:,:84]=self.geom[indices,k];pair[:,84:124]=self.emb[src]
        pair[:,124:164]=self.emb[t];pair[:,164:180]=self.pool.numpy()[0];pair[:,180:]=np.eye(3)[kind]
        pair[src==t,:3]=0.
        xy=self.xy[centers];near=xy[:,None,:]+OFFSETS
        nx=near[:,:,0].clip(0,self.w-1);ny=near[:,:,1].clip(0,self.h-1)
        mask=((nx==near[:,:,0])&(ny==near[:,:,1])&(self.b[ny,nx]>=3)&
              (self.b[xy[:,1,None],nx]>=3)&(self.b[ny,xy[:,0,None]]>=3))
        ds=ny*self.w+nx
        positions=np.concatenate((centers[:,None],ds),axis=1)
        prefix=self.dist[indices][:,positions].transpose(1,2,0).copy()
        readings=np.asarray(readings,np.float32)
        if mode=="no_sensors":readings=np.full_like(readings,-1)
        with torch.inference_mode():
            raw=self.net.read(self.embedding,self.pool,torch.zeros(n,dtype=torch.long),
                torch.from_numpy(xy.copy()),torch.from_numpy(readings)).numpy()[:,kind]
        tie=np.zeros((n,8,TIE),np.float32)
        tie[:,:,0]=(raw-np.max(np.where(mask,raw,-1e4),axis=1,keepdims=True)).clip(-8,0)/3
        tie[:,:,1:41]=self.emb[ds]-self.emb[centers,None,:]
        diff=self.xy[t]-xy
        tie[:,:,41]=(abs(diff).max(1)[:,None]-abs(self.xy[t]-near).max(2))
        tie[:,:,42]=self.front_bits[ds]/8
        tie[:,:,43]=np.einsum("nd,ad->na",diff,OFFSETS)/np.maximum(1,abs(diff).sum(1))[:,None]
        tie[:,:,44:46]=np.minimum(2,readings[:,None,:]/40)
        tie[:,:,46:48]=readings[:,None,:]>=0
        tie[:,:,48:51]=np.eye(3)[kind]
        tie[:,:,51]=1-(self.b==1).mean()
        if mode=="no_neighbors":tie[:,:,1:44]=0
        return pair,prefix,tie,mask

class Policy:
    def __init__(self,net,mode="full"):
        self.net=net.eval();self.mode=mode;self.planner=fixed()[1];self.route=RouteEncoder()
        self.snapshot=lru_cache(maxsize=2)(lambda memory,goal:Snapshot(spatial.board(memory,goal)))
        self.inputs=lru_cache(maxsize=64)(self._inputs)
        self.logits=lru_cache(maxsize=64)(self._logits)
        self.inspect=lru_cache(maxsize=64)(self._inspect)

    @torch.inference_mode()
    def _inputs(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        x,y=v.position;w=len(v.memory[0]);goal=(x+v.dx,y+v.dy)
        f,p,ids=self.route.encode(v)
        score=(torch.from_numpy(p)+self.planner.adjust(torch.from_numpy(f)).squeeze(-1)).numpy()
        action,kind=np.unravel_index(score.argmax(),score.shape);k=int(ids[action,kind])
        snap=self.snapshot(v.memory,goal)
        assert kind==snap.kinds[k]
        arrays=snap.query(k,[y*w+x],[[-1 if d is None else d for d in (v.fuel_distance,v.repair_distance)]],self.mode)
        pair,prefix,tie,mask=arrays
        return int(snap.targets[k]),(pair,prefix[0],tie[0],mask[0]),int(action)

    @torch.inference_mode()
    def _logits(self,v):
        _,arrays,_=self.inputs(v)
        pair,prefix,tie,mask=[torch.from_numpy(a) for a in arrays]
        z,h=self.net(pair[None],prefix[None,None],tie[None,None],mask[None,None])
        return z[0,0].numpy(),h[0,0].numpy()

    @torch.inference_mode()
    def _inspect(self,v):
        t,arrays,old=self.inputs(v)
        pair,prefix,tie,mask=arrays
        if not mask.any() or prefix[0].min()>=INF:return old,t,None,None
        z,h=self.logits(v)
        a=int(z.argmax())
        return a,t,float(h[0]),float(h[a+1])

    def __call__(self,v):return MOVES[self.inspect(v)[0]]

def load_policy(weights_path):
    net=Model();net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net)
