"""Choose a service direction when the other first-service order is publicly impossible."""
from functools import lru_cache
import numpy as np
from composed import late_scores
from first_refuel import no_prior_fuel
from fuel_repair_bridge import probability
from global_atlas import parent
from growth_sampling import readings
from layout_weights import draw,evidence
from maze.grid import destination
from maze.interface import Move
from service_order_bound import board,orders

MOVES=tuple(Move)


def options():
    return [(0,0)]+[(mode,cut) for mode in (1,2,3) for cut in (0,1,3,8)]


@lru_cache(1024)
def certificate(v,pair):
    raw,w,h,p,prev,goal,df,dr,_,_,fuel,health=evidence(v,pair)
    g=board(raw,w,h,goal)
    masks=np.zeros(8,np.uint8)
    for a,m in enumerate(MOVES):
        if destination(v.window,(1,1),m) is not None:
            dx,dy=m.value
            masks[a]=orders(g,p,p+dx+dy*w,prev,(df,dr),pair,fuel,health)
    return int(np.bitwise_or.reduce(masks)),masks


@lru_cache(512)
def repair_probability(v,pair):
    args=evidence(v,pair);layouts,_=draw(args,12)
    if len(layouts)<4:return None
    maps=np.frombuffer(b"".join(s for s,_ in layouts),np.uint8).reshape(len(layouts),-1)
    fields=readings(maps,args)
    assert (fields[:,:,0]==[v.fuel_distance,v.repair_distance]).all()
    return (fields[:,1,2:]==-1).mean(0)


def scores(v,pair,params):
    base=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,cut=params
    if not mode or not v.fuel_distance or v.repair_distance is None or not 0<=v.fuel-v.fuel_distance<=cut:
        return base,late
    if not no_prior_fuel(v.memory,v.position,v.fuel):return base,late
    kind,masks=certificate(v,pair)
    if kind==1:rates=probability(v,pair)
    elif kind==2 and mode!=1:rates=repair_probability(v,pair)
    else:return base,late
    if rates is None:return base,late
    own=int(base.argmax());ok=(masks&kind)!=0
    best=float(rates[ok].max())
    if best<(.80 if mode==3 else .60) or best-rates[own]<(.45 if mode==3 else .25):return base,late
    return np.where(ok & (rates>=best-1e-9),base,-np.inf),late
