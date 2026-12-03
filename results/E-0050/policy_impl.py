"""Physical actor using one transient door ordering from the current public view."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from policy import BlindView,MOVES
from guard_base import PhysicalNet,GuardedPolicy
from frontier import scene,select,N_FEATURES


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(N_FEATURES,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,3))

    def forward(self,x):
        return self.layers(x)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard=PhysicalNet()
        self.geometry=Geometry()
        self.gate=nn.Parameter(torch.tensor([-.55,1.3,0.,0.,0.,0.]))


def estimates(model,features):
    out=model(torch.as_tensor(features,dtype=torch.float32))
    costs=F.softplus(out[:,1:])*out.new_tensor([20.,64.])
    return (out[:,0].sigmoid().detach().cpu().numpy(),costs[:,0].detach().cpu().numpy(),costs[:,1].detach().cpu().numpy())


class Actor:
    def __init__(self,net,mode):
        self.net=net
        self.mode=mode
        self.guard=GuardedPolicy(net.guard)
        self.inputs=lru_cache(maxsize=64)(self._inputs)

    @torch.inference_mode()
    def _inputs(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x,prior,_,target=self.guard.inputs(view)
        base=int(self.net.guard(torch.from_numpy(x),torch.from_numpy(prior)).argmax())
        if self.mode=="base":
            return base,base,np.zeros(6,np.float32)
        state=scene(view,target)
        if not state.active:
            return base,base,np.zeros(6,np.float32)
        n=len(state.doors)
        if self.mode=="uniform":
            p,s,e=np.full(n,.5),state.cheb,np.full(n,2.)
        else:
            p,s,e=estimates(self.net.geometry,state.features)
        _,i=select(state.dist,p,s,e,2*sum(state.shape),self.mode!="myopic")(n,(1<<n)-1)
        feat=np.array([1.,p[i],np.log1p(state.dist[-1,i])/4,min(e[i],40)/40,
                       target==state.goal,state.reveal[i]],np.float32)
        return base,state.doors[i].first,feat

    def __call__(self,view):
        base,other,x=self.inputs(view)
        return MOVES[other if float(self.net.gate.detach().numpy()@x)>0 else base]


def load_policy(weights_path):
    payload=torch.load(weights_path,map_location="cpu",weights_only=True)
    net=Network()
    net.load_state_dict(payload["state"])
    return Actor(net.eval(),payload["mode"])
