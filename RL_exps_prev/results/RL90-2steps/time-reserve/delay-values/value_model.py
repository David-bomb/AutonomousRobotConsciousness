"""Matched two-head experiment with a frozen publicly observable spatial encoder."""
from functools import lru_cache
from importlib import import_module
from hashlib import sha256
import sys,os
from types import ModuleType
from pathlib import Path
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
FAM=ROOT/'results/RL90-2steps/directions/family-fuel'
@lru_cache(1)
def family():
    package='_reserve_frozen_fuel_'+sha256(str(FAM).encode()).hexdigest()[:12]
    if package not in sys.modules:
        m=ModuleType(package);m.__path__=[str(FAM)];sys.modules[package]=m
    return import_module(package+'.fuel_policy_local')
@lru_cache(2)
def spatial(device='cpu'):
    n=family().Spatial();n.load_state_dict(torch.load(FAM/'spatial-init.pt',map_location='cpu',weights_only=True));return n.to(device).eval().requires_grad_(False)
def unpack(t,device):
    model=spatial(device);z,p=model.latent(t[:,:651]);rz,rp=model.latent(t[:,879:1530]);j=t[:,1530:1538].long();rp=rp.gather(1,j[:,:,None].expand(-1,-1,3));prior=torch.cat((p,rp),-1)
    glob=torch.cat((t[:,651:687],t[:,1538:1603]),1);local=torch.cat((t[:,687:879].reshape(-1,8,24),t[:,1603:].reshape(-1,8,40)),2)
    return torch.cat((z,rz),1),prior,glob,local
class ValueNet(nn.Module):
    def __init__(self):
        super().__init__();self.context=nn.Sequential(nn.Linear(293,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,96),nn.SiLU())
        self.acts=nn.Sequential(nn.Linear(174,112),nn.LayerNorm(112),nn.SiLU(),nn.Linear(112,64),nn.SiLU());self.head=nn.Sequential(nn.Linear(192,80),nn.SiLU(),nn.Linear(80,11));self.register_buffer('ids',torch.eye(8))
        self.register_buffer('sg',torch.tensor([65,65]*4+[40]*5+[65]*9+[55]*8+[24,45,35,35,65,4]+[65]*50+[30]*10+[5]*5,dtype=torch.float32))
        self.register_buffer('sa',torch.tensor([1]+[2]*10+[24,22,22,1,1,1,4,4,1,1,1,1,1]+[2]*20+[45]*5+[36]*15,dtype=torch.float32))
    def forward(self,z,p,g,a):
        g=(g.float()-100)/self.sg;af=(a.float()-100)/self.sa;leg=af[:,:,0]>0
        z=self.context(torch.cat([z.float(),g],1));lp=torch.cat((p[:,:,:3].float().log_softmax(-1),p[:,:,3:].float().log_softmax(-1)),-1).clamp_min(-12)/4
        local=self.acts(torch.cat((z[:,None].expand(-1,8,-1),af,lp,self.ids[None].expand(len(g),-1,-1)),-1));mx=local.masked_fill(~leg[:,:,None],-30).amax(1,keepdim=True);mean=(local*leg[:,:,None]).sum(1,keepdim=True)/leg.sum(1).clamp_min(1)[:,None,None]
        return self.head(torch.cat((local,mx.expand_as(local),mean.expand_as(local)),-1))
