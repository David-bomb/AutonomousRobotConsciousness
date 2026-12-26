"""Observation-only service gradient estimator trained across thousands of independent mazes."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
SIDE=25
SCALARS=26
WIDTH=SIDE*SIDE+SCALARS
lib=ct.CDLL(str(HERE/"spatial.dll"))
ivec=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
byte=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
lib.spatial_input.argtypes=[ct.c_char_p,*([ct.c_int]*3),ivec,ivec,ivec,*([ct.c_int]*5),byte,ivec]
lib.spatial_input.restype=None
lib.sample_walks.argtypes=[ct.c_char_p,*([ct.c_int]*4),ct.c_uint32,ct.c_int,byte]
lib.sample_walks.restype=ct.c_int

class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(8,8)
        self.conv=nn.Sequential(nn.Conv2d(8,20,3,padding=1),nn.SiLU(),
            nn.Conv2d(20,28,3,stride=2,padding=1),nn.BatchNorm2d(28),nn.SiLU(),
            nn.Conv2d(28,40,3,stride=2,padding=1),nn.BatchNorm2d(40),nn.SiLU(),
            nn.Conv2d(40,48,3,stride=2,padding=1),nn.BatchNorm2d(48),nn.SiLU(),nn.Flatten())
        self.geometry=nn.Sequential(nn.Linear(SCALARS,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,80),nn.SiLU())
        self.net=nn.Sequential(nn.Linear(48*4*4+80,192),nn.LayerNorm(192),nn.SiLU(),
                               nn.Linear(192,96),nn.SiLU(),nn.Linear(96,24))
        self.register_buffer("scales",torch.tensor([25]*10+[30,30,2,2,1,1,1,1,25,25,30,30,60,60,1,25],dtype=torch.float32))
    def forward(self,x):
        patch=x[:,:SIDE*SIDE].long().reshape(-1,SIDE,SIDE)
        patch=self.embedding(patch).permute(0,3,1,2)
        geo=(x[:,SIDE*SIDE:].float()-100)/self.scales
        return self.net(torch.cat([self.conv(patch),self.geometry(geo)],1)).reshape(-1,8,3)

@lru_cache(640)
def sites(memory,goal):
    w=len(memory[0])
    result=[y*w+x for symbol in "FR" for y,line in enumerate(memory) for x,c in enumerate(line) if c==symbol]
    return np.array([*result,goal],dtype=np.int32)

class SensorImage:
    def __init__(self,path):
        self.net=Spatial();self.net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.net.eval().requires_grad_(False)
    @torch.inference_mode()
    def gradients(self,v,previous):
        w=len(v.memory[0]);x,y=v.position;p=y*w+x;goal=p+w*v.dy+v.dx
        ids=sites(v.memory,goal);board="".join(v.memory).encode()
        now=np.array([v.fuel_distance,v.repair_distance],dtype=np.int32)
        prev=np.array([-1 if z is None else z for z in previous],dtype=np.int32)
        ux,uy=v.last_move.value if v.moved else (0,0)
        inp=np.empty((2,WIDTH),dtype=np.uint8);perm=np.empty((2,8),dtype=np.int32)
        for k in range(2):
            lib.spatial_input(board,w,len(v.memory),p,ids,now,prev,ux,uy,v.fuel,v.health,k,inp[k],perm[k])
        out=self.net(torch.from_numpy(inp)).softmax(2).numpy()[:,:,0]
        return np.stack([out[i,perm[i]] for i in range(2)],axis=1)
