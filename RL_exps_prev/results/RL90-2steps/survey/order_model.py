"""Learn the viability of F-first, R-first and direct exit from the current observed service geometry."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from policy import HERE

lib=ct.CDLL(str(HERE/"order.dll"))
lib.order_fields.argtypes=[ct.c_char_p,*([ct.c_int]*4),np.ctypeslib.ndpointer(np.int32)]
lib.order_fields.restype=None

@lru_cache(2048)
def metric(memory,pos,goal):
    w=len(memory[0]);out=np.empty((5,6,3),dtype=np.int32)
    lib.order_fields("".join(memory).encode(),w,len(memory),pos,goal,out)
    return out
@lru_cache(2048)
def service_xy(mem):
    return [(x,y) for ch in "FR" for y,line in enumerate(mem) for x,c in enumerate(line) if c==ch]

def featurize(v,pair,resources=None):
    x,y=v.position;w=len(v.memory[0]);goal=(x+v.dx,y+v.dy);g=goal[1]*w+goal[0]
    lengths=metric(v.memory,y*w+x,g)
    f,h=resources if resources is not None else (v.fuel,v.health)
    stock=np.array([f,2*h-1]);d=np.array([v.fuel_distance,v.repair_distance])
    prev=np.array([-1 if i is None else i for i in pair]);points=service_xy(v.memory)+[goal]
    ordering=[]
    for k in (0,1):
        def rank(i):
            known,_,sparse=lengths[i,5];px,py=points[i]
            return (min(known,1.6*sparse),abs(px-x)+abs(py-y),abs(px-x))
        ordering.extend(sorted([2*k,2*k+1],key=rank))
    ordering.append(4)
    mat=lengths[ordering][:,ordering+[5],:]
    vals=[stock/100,d/45,np.clip((stock-d)/10,-4,4),np.clip((stock[::-1]-2*d-d[::-1])/15,-4,4),
          np.where(prev<0,0,prev-d),(prev>=0).astype(float),[w/35,len(v.memory)/35]]
    for i in ordering:
        px,py=points[i];rx,ry=abs(px-x),abs(py-y)
        vals.append([min(rx,ry)/35,max(rx,ry)/35])
    vals.extend([np.minimum(mat,150).flatten()/75,(mat[:,:,0]<300).flatten(),
                 np.clip((mat[:,:,2]-mat[:,:,1]).flatten()/8,0,4)])
    return np.concatenate(vals).astype(np.float32)

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(n,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),
                                  nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,18))
    def forward(self,x):return self.layers(x).reshape(-1,3,6)

class Order:
    def __init__(self,path):
        pack=torch.load(path,map_location="cpu",weights_only=True)
        self.net=Net(pack["n"]);self.net.load_state_dict(pack["state"]);self.net.eval().requires_grad_(False)
    @torch.inference_mode()
    def values(self,v,pair):
        inputs=torch.from_numpy(featurize(v,pair)[None])
        return self.net(inputs)[0].sigmoid().numpy()
