"""Learn the probability that a legal direction must return through this cell before every landmark."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from composed import late_scores
from first_refuel import no_prior_fuel
from global_atlas import HERE,parent
from growth_sampling import readings
from layout_weights import draw,evidence
from pocket_policy import MOVES,library
from maze.grid import destination
import ctypes as ct


def domain(v):
    return (v.fuel_distance is not None and v.repair_distance is not None and
            0<v.fuel_distance and 0<=v.fuel-v.fuel_distance<=8 and
            no_prior_fuel(v.memory,v.position,v.fuel))


def options():
    return [(0,0,0)]+[(mode,cut,threshold) for mode in (1,2,3)
                        for cut,threshold in ((3,.60),(3,.82),(8,.60),(8,.82))]


def pocket_bits(flat,w,h,goal,p):
    buf=ct.create_string_buffer(w*h)
    assert library().resource_pockets(flat,w,h,goal,buf)==1
    bit=buf.raw[p]
    return np.array([(bit>>j)&1 for j in range(8)],float)


@lru_cache(768)
def features(v,pair):
    args=evidence(v,pair)
    raw,w,h,p,prev,goal,fd,rd,pf,pr,f,hp=args
    x,y=v.position;legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    qs=parent().adjust(v,pair);own=int(qs.argmax())
    rank=np.clip((qs-qs[legal].max())/max(.5,float(qs[legal].std())),-8,0.)
    layouts,_=draw(args,12)
    rates=np.zeros((8,8));n=len(layouts)
    if n:
        mats=np.frombuffer(b"".join(flat for flat,_ in layouts),np.uint8).reshape(n,w*h)
        vals=readings(mats,args)
        assert (vals[:,:,0]==[fd,rd]).all()
        delta=vals[:,:,2:]
        masks=np.stack([pocket_bits(flat,w,h,goal,p) for flat,_ in layouts])
        same=(delta[:,0,:]==1)&(delta[:,1,:]==1)
        assert (masks<=same).all()
        rates=np.stack((masks.mean(0),same.mean(0),(delta[:,0,:]==1).mean(0),
                        (delta[:,1,:]==1).mean(0),(delta[:,0,:]==-1).mean(0),
                        (delta[:,1,:]==-1).mean(0),(delta[:,0,:]==0).mean(0),
                        (delta[:,1,:]==0).mean(0)),axis=1)
    landmarks=[[divmod(i,w)[::-1] for i,c in enumerate(raw) if c==label] for label in b"FR"]
    last=v.last_move.value if v.moved else (0,0)
    fields=[]
    for a,move in enumerate(MOVES):
        dx,dy=move.value;xx,yy=x+dx,y+dy
        is_back=(dx,dy)==(-last[0],-last[1])
        feature=[rank[a],float(a==own),n/12,abs(dx*dy),int(is_back),
                 (pf-fd) if is_back and pf>=0 else 0,(pr-rd) if is_back and pr>=0 else 0,
                 np.clip((f-fd)/8,0,1),np.clip((2*hp-rd)/50,-1,1),fd/40,rd/40,
                 (w+h)/74,raw.count(b"?")/len(raw)]
        for sites in [*landmarks,[(goal%w,goal//w)]]:
            distances=sorted((abs(sx-x)+abs(sy-y),abs(sx-xx)+abs(sy-yy)-abs(sx-x)-abs(sy-y)) for sx,sy in sites)
            for distance,change in distances:feature.extend((distance/50,change/2))
        for radius in (1,2):
            tiles=[v.memory[j][i] for j in range(yy-radius,yy+radius+1) for i in range(xx-radius,xx+radius+1)
                   if 0<=i<w and 0<=j<h]
            feature.extend((tiles.count("?")/len(tiles),tiles.count("#")/len(tiles)))
        fields.append([*rates[a],*feature])
    return np.asarray(fields,np.float32),legal,own,n


def network(dim):
    return nn.Sequential(nn.Linear(dim,40),nn.LayerNorm(40),nn.SiLU(),nn.Linear(40,20),nn.SiLU(),nn.Linear(20,1))


@lru_cache(1)
def fitted():
    data=torch.load(HERE/"early-pocket.pt",weights_only=True,map_location="cpu")
    net=network(data["dim"]);net.load_state_dict(data["state"]);net.eval().requires_grad_(False)
    return net,data["mean"].numpy(),data["scale"].numpy()


@torch.inference_mode()
def estimate(x):
    net,m,s=fitted()
    return net(torch.from_numpy(np.clip((x-m)/s,-6,6))).sigmoid().squeeze(-1).numpy()


def scores(v,pair,params):
    base=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,cut,threshold=params
    if not mode or not domain(v) or v.fuel-v.fuel_distance>cut:return base,late
    x,legal,own,n=features(v,pair)
    risk=x[:,0] if mode==1 else estimate(x)
    if mode==3 and n:risk=(x[:,0]+risk)/2
    if risk[own]<threshold:return base,late
    candidates=legal & (risk<=min(.45,risk[own]-.25))
    if not candidates.any():return base,late
    return np.where(candidates,base,-np.inf),late
