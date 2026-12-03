"""Select F/R service emphasis from learned viability under several travel allowances."""
from functools import lru_cache
import numpy as np
from fusion import fields
from order_model import HERE,Order
from policy import MOVES
from maze.grid import destination

@lru_cache(1)
def mission_net():return Order(HERE/"order.pt")

@lru_cache(8192)
def service_values(v,pair):return mission_net().values(v,pair)

def options():
    # archive bias, service-gradient scale, order confidence, detour sensitivity,
    # image share at tight forks, parent viability scale, last-descent persistence.
    opts=[(.52,.8,0.,0.,0.,.70,0.)]
    for order in (1.25,3.,5.):
        opts.extend([(.48,.9,order,.65,.4,.70,0.),(.50,1.1,order,1.,.65,.55,.28),
                     (.36,1.18,order,1.3,.7,.65,.60)])
    opts.extend([(.63,1.05,7.,1.,.70,.60,.4),(.40,1.,8.,.80,.25,.75,.65)])
    return opts

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    mask,own,viable,expert,grad,img,evidence=fields(v,pair)
    bias,gain,order,detour,spatial,risk,stay=theta
    d=np.array([v.fuel_distance,v.repair_distance],float);stocks=np.array([v.fuel,2*v.health-1])
    slack=stocks-d
    priority=-slack/5+.8*np.clip((stocks[::-1]-2*d-d[::-1])/8,-3,3)
    if order:
        forecasts=service_values(v,pair)[:2]
        # Distribution over extra travel for noisy, partially observed route following.
        target=(.25*forecasts[:,0]+.35*forecasts[:,1]+.25*forecasts[:,2]+.15*forecasts[:,3])
        durable=(forecasts[:,2:5]@np.array([.4,.35,.25]))
        logits=np.log((.04+target)/np.maximum(.04,1.04-target))+detour*durable
        priority+=order*(logits-logits.mean())
        priority+=stay*np.array([0 if last is None else np.clip(last-current,-1,1)
                                 for last,current in zip(pair,d)])
    priority[d==0]=-1e4
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    blend=spatial*np.clip((9-slack)/4,0.,1.)
    g=grad*(1-blend)+img*blend
    if order:
        for k in (0,1):
            possible=(evidence[:,k,1]>.5)&mask
            if possible.any():
                g[~possible,k]=0.
                if possible.sum()==1:g[possible,k]=1.
            g[evidence[:,k,0]>.5,k]=1.
    q=gain*(g@mix)+risk*viable+.3*expert
    q[own]+=bias
    return np.where(mask,q,-1.e6)
