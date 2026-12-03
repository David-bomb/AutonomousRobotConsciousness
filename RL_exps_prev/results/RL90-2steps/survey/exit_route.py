"""Learn when an exit approach is feasible before another workshop trip."""
from functools import lru_cache
import numpy as np
from rescue_model import reference
from goal_model import prediction
from mission import service_values
from order_model import metric
from policy import MOVES
from maze.grid import destination
from release_phase import fields as frontier

def options():
    # Required range probability, network direction weight, unsurveyed-fork penalty, station gate.
    fixed=[(2.,0.,0,0)]
    for cutoff in (.40,.60,.78):
        fixed.extend([(cutoff,.8,0,0),(cutoff,1.6,2,0),(cutoff,2.5,4,1),(cutoff,1.65,1,2)])
    return fixed

@lru_cache(2048)
def estimates(v,pair):
    x,y=v.position;w=len(v.memory[0]);goal=(y+v.dy)*w+x+v.dx
    lengths=metric(v.memory,y*w+x,goal)
    lower=lengths[4,5,1]
    direction,hist,reach=prediction(v,pair)
    raw,state=frontier(v,False)
    guide=.32*raw[:,7]+.28*raw[:,8]+.20*raw[:,5]+.20*raw[:,10]
    reserve=min(v.fuel,2*v.health-1);cdf=float(hist[:max(0,min(36,(reserve+1)//4))].sum())
    order=service_values(v,pair)
    return direction,reach,guide,cdf,lower,order

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    base,mask,_,_,_=reference(v,pair)
    cutoff,mass,level,scope=theta
    if not mass:return base
    # The common case of a fresh fuel supply and an unrenewed health budget.
    if scope==0 and not (v.fuel>=60 and 2*v.health-1<125):return base
    if scope==1 and max(v.fuel,v.health)<65:return base
    direction,reach,guide,cdf,lower,order=estimates(v,pair)
    if lower>min(v.fuel,2*v.health-1):return base
    chance=.52*reach[level]+.25*cdf+.23*order[2,0]
    if scope==2:
        station_chance=max(order[0,2],order[1,2])
        if station_chance>.75 and min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>1:return base
    intensity=np.clip((chance-cutoff)/.20,0,1)
    add=mass*intensity*(.72*direction+.28*guide)
    return np.where(mask,base+add,-1.e6)
