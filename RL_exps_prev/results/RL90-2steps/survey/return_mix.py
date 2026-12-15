"""Apply independently trained terminal-return scores only on actual early-action disagreements."""
from functools import lru_cache
import sys
import numpy as np
from fusion import fields
from policy import HERE,MOVES
from maze.grid import destination
sys.path.append(str(HERE.parent/"returns"))

@lru_cache(1)
def heads():
    from structured import head as q3
    from post_policy import head as q4
    return q3("spatialq3.json@1.0"),q4("posteriorq4-full.post@1.4")

@lru_cache(4096)
def estimates(v,pair):
    mask,own,viable,expert,grad,image,evidence=fields(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance]);stock=np.array([v.fuel,2*v.health-1])
    priority=-(stock-d)/5+.8*np.clip((stock[::-1]-2*d-d[::-1])/8,-3,3);priority[d==0]=-100
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    main=.8*(grad@mix)+.7*viable+.3*expert;main[own]+=.52;main[~mask]=-1.e6
    a=int(main.argmax());q3,q4=heads()
    return mask,a,own,main,q3(v,pair,a),q4(v,pair,a),q4(v,pair,own)

def options():return [(0.,0.,0.,0.),(.7,.5,0.,.6),(1.3,.7,0.,1.),(.8,1.,.5,.7),
                     (.45,.8,1.,1.),(.7,.5,1.,.3),(1.4,.2,1.,.4),(.8,.3,0.,1.8),(.7,1.,1.,1.6)]

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    mask,a,old,base,q3,q4,q4old=estimates(v,pair)
    strength,share,need,threshold=theta
    if not strength:return base
    weights=np.array([1-share,share,.35]);voters=(q3,q4,q4old)
    votes=np.stack([np.exp(((z-z[mask].max())/.8).clip(-15,0)) for z in voters])
    alt=weights@votes;choice=int(np.where(mask,alt,-1.e6).argmax())
    if choice==a or (need and sum(int(z.argmax()==choice) for z in voters)<2):return base
    support=float(alt[choice]-alt[a])
    if support<=.20*threshold:return base
    q=base+strength*alt
    return np.where(mask,q,-1.e6)
