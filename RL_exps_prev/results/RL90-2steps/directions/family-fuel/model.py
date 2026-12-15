"""Equal-capacity nearest-F mixture models. Inference has no family or tier input."""
import torch
from torch import nn
from torch.nn import functional as F
try:from .encoder import SP,G,A
except ImportError:from encoder import SP,G,A

class Spatial(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Embedding(8,8)
        self.conv=nn.Sequential(nn.Conv2d(8,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,28,3,stride=2,padding=1),nn.BatchNorm2d(28),nn.SiLU(),nn.Conv2d(28,40,3,stride=2,padding=1),nn.BatchNorm2d(40),nn.SiLU(),nn.Conv2d(40,48,3,stride=2,padding=1),nn.BatchNorm2d(48),nn.SiLU(),nn.Flatten())
        self.geometry=nn.Sequential(nn.Linear(26,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,80),nn.SiLU());self.net=nn.Sequential(nn.Linear(48*4*4+80,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,24))
        self.register_buffer('scales',torch.tensor([25]*10+[30,30,2,2,1,1,1,1,25,25,30,30,60,60,1,25],dtype=torch.float32))
    def latent(self,x):
        im=self.embedding(x[:,:625].long().reshape(-1,25,25)).permute(0,3,1,2);geo=(x[:,625:SP].float()-100)/self.scales
        z=self.net[:-1](torch.cat([self.conv(im),self.geometry(geo)],1));return z,self.net[-1](z).reshape(-1,8,3)

class Experts(nn.Module):
    def __init__(self):
        super().__init__();self.context=nn.Sequential(nn.Linear(96+G,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU());self.router=nn.Sequential(nn.Linear(64+22,36),nn.SiLU(),nn.Linear(36,4))
        self.action=nn.Sequential(nn.Linear(64+A+8+3,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,48),nn.SiLU(),nn.Linear(48,12));self.register_buffer('actions',torch.eye(8));self.register_buffer('scale_g',torch.tensor([65,65]*4+[40]*5+[65]*9+[55]*8+[24,45,35,35,65,4],dtype=torch.float32));self.register_buffer('scale_a',torch.tensor([1]+[2]*10+[24,22,22,1,1,1,4,4,1,1,1,1,1],dtype=torch.float32))
    def forward(self,latent,prior,geo,actions):
        g=(geo.float()-100)/self.scale_g;aa=(actions.float()-100)/self.scale_a;context=self.context(torch.cat([latent.float(),g],1));routing=self.router(torch.cat([context,g[:,:22]],1));bs=len(g)
        local=torch.cat((context[:,None,:].expand(-1,8,-1),aa,self.actions[None].expand(bs,-1,-1),prior.float().log_softmax(-1).clamp_min(-10)/3),-1)
        corrections=self.action(local).reshape(bs,8,4,3);experts=prior.float()[:,:,None]+corrections
        mix=torch.logsumexp(experts.log_softmax(-1)+routing.log_softmax(-1)[:,None,:,None],2);return mix,experts,routing

def split(x):return x[:,SP:SP+G],x[:,SP+G:].reshape(-1,8,A)
