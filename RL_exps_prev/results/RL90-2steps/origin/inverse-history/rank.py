"""Learn a distribution over origin cells from labeled training episodes, then forget the episode."""
from pathlib import Path
from functools import lru_cache
if __package__:
    from .runtime_local import np,torch
    from .history import distribution
else:
    from runtime_local import np,torch
    from history import distribution
from torch import nn
HERE=Path(__file__).resolve().parent
def candidate_features(v,ev):
    c,local,info,feas,post,goals=ev;w=len(v.memory[0]);h=len(v.memory);flat="".join(v.memory)
    sx=c[:,0]%w;sy=c[:,0]//w;x,y=v.position
    small_t=np.minimum(85,np.where(feas,np.arange(85)[None,:],1000).min(1));bounded=np.minimum(84,small_t)
    viable=feas.any(1);t0=c[:,3];geo_t=min(t0)
    xy=abs(sx-x)+abs(sy-y);dF=c[:,7:9].min(1);dR=c[:,9:11].min(1)
    coords=set(zip(sx,sy));dirs=((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1))
    nnb=np.array([sum((i+dx,j+dy) in coords for dx,dy in dirs) for i,j in zip(sx,sy)])
    roadnb=np.array([sum(flat[(j+dy)*w+i+dx] not in "?#" for dx,dy in dirs) for i,j in zip(sx,sy)])
    p=distribution(ev,"inv");cs=p.sum((1,2))
    cols=[viable,small_t/30,(small_t-geo_t)/10,t0/30,(t0-geo_t)/10,c[:,1]/25,c[:,2]/25,
          (c[:,2].max()-c[:,2])/12,(t0-c[:,2])/15,c[:,5],c[:,6],nnb/6,roadnb/6,xy/25,
          (sx-x)/25,(sy-y)/25,sx/w,sy/h,(sx%2+sy%2)/2,
          np.minimum(8,np.maximum(-8,dF-v.fuel_distance))/8,np.minimum(8,np.maximum(-8,dR-v.repair_distance))/8,
          dF/40,dR/40,c[:,11]/65,((v.fuel+bounded)<(v.health+bounded//2)),
          (v.fuel+bounded-v.health-bounded//2)/30,feas.sum(1)/50,cs,np.log(np.maximum(cs,1e-8))/14]
    cols.extend(np.minimum(c[:,i],85)/60 for i in range(7,17))
    cols.extend([np.full(len(c),z) for z in (v.fuel/50,v.health/50,v.fuel_distance/40,v.repair_distance/40,info[2]/15)])
    return np.stack(cols,1).astype(np.float32)
class Rank(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Linear(n,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,x):return self.net(x).squeeze(-1)
@lru_cache(1)
def load():
    d=torch.load(HERE/"origin-rank.pt",map_location="cpu",weights_only=True)
    m=Rank(d["size"]);m.load_state_dict(d["weights"]);return m.eval().requires_grad_(False)
@torch.inference_mode()
def ranked(v,ev):
    c,local,info,feas,post,goals=ev;features=candidate_features(v,ev)
    logits=load()(torch.from_numpy(features)).numpy()
    if not feas.any():return distribution(ev,"inv")
    logits=np.where(feas.any(1),logits,-1000);weights=np.exp(logits-logits.max());weights/=weights.sum()
    t=np.arange(85)[None,:];first=np.where(feas,t,1000).min(1)
    # On fit/cal the duration conditioned on its actual origin is usually minimal.
    # Keep a short tail for physically possible revisits.
    time=np.where(feas,np.exp(-2.2*np.maximum(0,t-first[:,None])),0.)
    time/=np.maximum(1,time.sum(1,keepdims=True))
    kinds=post/np.maximum(1e-29,post.sum(2,keepdims=True))
    return kinds*time[:,:,None]*weights[:,None,None]
