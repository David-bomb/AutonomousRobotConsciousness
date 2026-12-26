"""Predict distance and direction to the unsensed exit from ordinary memory and service gauges."""
import ctypes as ct
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from directional import DirectionNet,rotate,action_map
from spatial_model import byte,ivec,WIDTH,HERE,sites

kernel=ct.CDLL(str(HERE/"goal_data.dll"))
kernel.goal_observation.argtypes=[ct.c_char_p,*([ct.c_int]*3),ivec,ivec,ivec,*([ct.c_int]*4),byte,ivec]
kernel.goal_observation.restype=None
kernel.goal_samples.argtypes=[ct.c_char_p,*([ct.c_int]*4),ct.c_uint32,ct.c_int,byte]
kernel.goal_samples.restype=ct.c_int

class GoalNet(nn.Module):
    def __init__(self):
        super().__init__();self.body=DirectionNet()
        self.length=nn.Sequential(nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,43))
    def forward(self,x):
        tokens=self.body.action[:-1](self.body.tokens(x))
        action=self.body.action[-1](tokens)
        pred=self.length(torch.cat([tokens.mean(1),tokens.amax(1)],1))
        return action,pred[:,:36],pred[:,36:]

@lru_cache(1)
def model():
    n=GoalNet();n.load_state_dict(torch.load(HERE/"goal.pt",map_location="cpu",weights_only=True))
    return n.eval().requires_grad_(False)

@lru_cache(4096)
def observed_input(v,pair):
    x,y=v.position;w=len(v.memory[0]);p=y*w+x;target=p+w*v.dy+v.dx
    ids=sites(v.memory,target);now=np.array([v.fuel_distance,v.repair_distance],np.int32)
    prev=np.array([-1 if d is None else d for d in pair],np.int32)
    dx,dy=v.last_move.value if v.moved else (0,0)
    out=np.empty((1,WIDTH),np.uint8);perm=np.empty(8,np.int32)
    kernel.goal_observation("".join(v.memory).encode(),w,len(v.memory),p,ids,now,prev,dx,dy,v.fuel,v.health,out,perm)
    return out,perm

@lru_cache(4096)
@torch.inference_mode()
def prediction(v,pair):
    out,perm=observed_input(v,pair);a=torch.from_numpy(out);rotations=(0,2)
    sign,distance,reachable=model()(torch.cat([rotate(a,t) for t in rotations]))
    s=sum(sign[i,action_map(t)].softmax(1)[:,0] for i,t in enumerate(rotations))/len(rotations)
    return s.numpy()[perm],distance.softmax(1).mean(0).numpy(),reachable.sigmoid().mean(0).numpy()
