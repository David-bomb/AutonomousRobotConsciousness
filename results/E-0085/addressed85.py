"""A single observation predicts coherent future moves to each public address."""
from functools import lru_cache
import torch.nn.functional as F
from torch import nn
from common85 import BlindView, MOVES, OFFSETS, np, torch
from mass_policy import Encoder as ServiceEncoder
from policy_impl import features
from service_expert import Network as ServiceNetwork


def overview_bins(scalar,target):
    sizes=torch.expm1(scalar[:,4:6].double()*5).round().long().clamp_min(1)
    point=(target[:,4:6].double()*(sizes-1)).round().long()
    return (9*point//sizes).clamp(0,8)


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(8,16,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(16,24,3,stride=2,padding=1),nn.SiLU(),
                                 nn.Conv2d(24,24,3,stride=2,padding=1),nn.SiLU(),nn.Flatten())
        self.overview=nn.Sequential(nn.Conv2d(8,12,3,stride=2,padding=1),nn.SiLU(),nn.Flatten())
        self.embed=nn.Sequential(nn.Linear(600+300+18+9,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU())
        self.modes=nn.Linear(96,4)
        self.moves=nn.Linear(96,4*8*8)

    def forward(self,local,overview,scalar,target):
        batch=len(local)
        obs=F.one_hot(local.long(),7).permute(0,3,1,2).float()
        dx,dy=target[:,0].long(),target[:,1].long()
        within=(dx.abs()<=8)&(dy.abs()<=8)
        marker=obs.new_zeros(batch,1,17,17)
        marker[within,0,dy[within]+8,dx[within]+8]=1
        globe=obs.new_zeros(batch,1,9,9)
        xy=overview_bins(scalar,target)
        globe[torch.arange(batch,device=local.device),0,xy[:,1],xy[:,0]]=1
        route=torch.cat([target[:,:2].clamp(-64,64)/16,target[:,2:]],-1)
        z=self.embed(torch.cat([self.local(torch.cat([obs,marker],1)),
                                self.overview(torch.cat([overview.float(),globe],1)),
                                scalar.float(),route],1))
        return self.modes(z),self.moves(z).reshape(batch,4,8,8)


def graph(local):
    height,width=local.shape
    y,x=np.indices((height,width))
    ny=y.ravel()[:,None]+OFFSETS[:,1]
    nx=x.ravel()[:,None]+OFFSETS[:,0]
    inside=(nx>=0)&(nx<width)&(ny>=0)&(ny<height)
    cy,cx=ny.clip(0,height-1),nx.clip(0,width-1)
    road=(local!=0)&(local!=2)
    legal=(inside&road.ravel()[:,None]&road[cy,cx]&road[y.ravel()[:,None],cx]&road[cy,x.ravel()[:,None]])
    return cy*width+cx,legal


def decode(local, weights, probs, targets, mode, horizon=8):
    """Unnormalized masses conditional on prefix feasibility, including terminal absorption."""
    n,k=weights.shape
    h,w=local.shape
    center=(h//2)*w+w//2
    nxt,leg=graph(local)
    if mode=="single":
        horizon=1
    if mode=="independent":
        probs=(weights[:,:,None,None]*probs).sum(1,keepdims=True)
        weights=np.ones((n,1),dtype=probs.dtype)
        k=1
    elif mode not in ("joint","single"):
        raise ValueError(mode)
    terminal=np.broadcast_to(local.ravel()==6,(n,h*w)).copy()
    tx=targets[:,0].astype(int)+w//2
    ty=targets[:,1].astype(int)+h//2
    inside=(tx>=0)&(tx<w)&(ty>=0)&(ty<h)
    terminal[np.flatnonzero(inside),ty[inside]*w+tx[inside]]=True
    value=np.ones((n,k,h*w),dtype=probs.dtype)
    y,x=np.indices((h,w))
    radius=np.maximum(abs(y-h//2),abs(x-w//2)).ravel()
    for t in range(horizon-1,0,-1):
        at=np.flatnonzero(radius<=t)
        # A move from one of these cells remains within the next temporal layer.
        following=value[:,:,nxt[at]]
        alive=np.einsum("nkca,nka,ca->nkc",following,probs[:,:,t],leg[at],optimize=False)
        value[:,:,at]=np.where(terminal[:,None,at],1.,alive)
    raw=(weights[:,:,None]*probs[:,:,0]*value[:,:,nxt[center]]).sum(1)*leg[center]
    return raw


def normalized(raw,legal):
    s=raw.sum(-1,keepdims=True)
    fallback=np.asarray(legal,float)
    if fallback.sum()==0:
        fallback=np.eye(8)[0]
    fallback=fallback/fallback.sum()
    return np.divide(raw,s,out=np.broadcast_to(fallback,raw.shape).copy(),where=s>0)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.service=ServiceNetwork().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(85002)
            self.route=Sequence()
            torch.random.default_generator.manual_seed(85006)
            self.physical=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.physical[-1].weight)
        nn.init.zeros_(self.physical[-1].bias)
        self.register_buffer("method",torch.tensor(0))
        self.register_buffer("base_mass",torch.tensor(.30))
        self.register_buffer("base_only",torch.tensor(False))

    def forward(self,x,prior):
        logits=prior.clamp_min(1e-12).log()+self.physical(x).squeeze(-1)
        return logits.masked_fill(prior<=0,-torch.inf)


class Actor:
    def __init__(self,model):
        self.model=model.eval()
        self.source=ServiceEncoder(model.service)
        self.inputs=lru_cache(maxsize=64)(self._inputs)

    @torch.no_grad()
    def _inputs(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        _,rank,public,base,sites=self.source.encode(view)
        one=np.eye(8,dtype=np.float32)[base]
        if self.model.base_only:
            return np.zeros((8,32),np.float32),one
        stamp,world,scalar,legal=features(view)
        px,py=view.position
        w,h=len(view.memory[0]),len(view.memory)
        gx,gy=px+view.dx,py+view.dy
        xx,yy=sites%w,sites//w
        kind=np.array([0 if (x==gx and y==gy) else 1 if view.memory[y][x]=="F" else 2
                       for x,y in zip(xx,yy)])
        query=np.column_stack([xx-px,yy-py,(xx-px)/max(1,w-1),(yy-py)/max(1,h-1),
                               xx/max(1,w-1),yy/max(1,h-1),kind==0,kind==1,kind==2]).astype(np.float32)
        def copies(arr):
            return torch.from_numpy(arr).unsqueeze(0).expand(len(sites),*arr.shape)
        mix,probs=self.model.route(copies(stamp),copies(world),copies(scalar),torch.from_numpy(query))
        mode=("joint","independent","single")[int(self.model.method)]
        raw=decode(stamp,mix.softmax(-1).numpy(),probs.softmax(-1).numpy(),query,mode)
        p=normalized(raw,legal)
        weight=torch.from_numpy(rank).softmax(-1).numpy()
        mass=weight@p
        public_mass=np.bincount(public,weight,minlength=8)
        b=float(self.model.base_mass)
        prior=((1-b)*mass+b*one).astype(np.float32)
        x=np.zeros((8,32),np.float32)
        x[:,:18]=scalar
        x[:,18:26]=np.eye(8)
        x[:,26]=mass
        x[:,27]=public_mass
        x[:,28]=one
        x[:,29]=legal
        x[:,30:32]=OFFSETS
        return x,prior

    @torch.no_grad()
    def __call__(self,view):
        x,prior=self.inputs(view)
        a=int(self.model(torch.from_numpy(x),torch.from_numpy(prior)).argmax())
        return MOVES[a]


def load_policy(weights_path):
    model=Model()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Actor(model)
