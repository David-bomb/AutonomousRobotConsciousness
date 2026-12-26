"""Fit service commitment by physical returns and use measured descent on tight branches."""
from functools import lru_cache
import numpy as np
from fusion import fields
from mission import service_values
from policy import MOVES
from maze.grid import destination

def options():
    # Initial fuel reserve, allowance per unknown service leg, descending-direction weight, proof preference.
    variants=[(0.,0.,0.,0.)]
    for reserve in (3.,9.,18.,30.):
        for error,mass in ((.12,1.),(.25,2.),(.4,3.5)):
            variants.append((reserve,error,mass,1.))
    variants.extend([(14.,.28,3.,2.),(22.,.4,4.,2.),(9.,.16,1.6,0.)])
    return variants

@lru_cache(4096)
def homing_fields(v,pair):
    mask,own,viable,expert,grad,image,evidence=fields(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance],float);stocks=np.array([v.fuel,2*v.health-1],float)
    slack=stocks-d
    priority=-slack/5+.8*np.clip((stocks[::-1]-2*d-d[::-1])/8,-3,3);priority[d==0]=-1.e4
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    base=.8*(grad@mix)+.7*viable+.3*expert;base[own]+=.52
    proven=(evidence[:,:,0]>.5)&mask[:,None];possible=(evidence[:,:,1]>.5)&mask[:,None]
    p=.48*grad+.52*image
    for k in (0,1):
        if not possible[:,k].any():possible[:,k]=mask
        if v.moved and pair[k] is not None:
            reverse=MOVES.index(type(v.last_move)((-v.last_move.value[0],-v.last_move.value[1])))
            if pair[k]<d[k]:proven[reverse,k]=True;possible[reverse,k]=True
            else:possible[reverse,k]=False
        if possible[:,k].sum()==1:proven[:,k]|=possible[:,k]
        p[~possible[:,k],k]=0.;p[proven[:,k],k]=1.
    return mask,viable,expert,d,stocks,slack,mix,base,p,proven,possible

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    mask,viable,expert,d,stock,slack,mix,base,p,proven,possible=homing_fields(v,pair)
    reserve,error,mass,prefer=theta
    if not mass:return np.where(mask,base,-1.e6)
    order=service_values(v,pair)
    # A long still-unseen route usually requires more physical probe steps than a short known one.
    allowance=reserve+error*d
    pressure=np.clip((allowance+2-slack)/np.maximum(2,allowance),0,1)
    # Compare the spare moves of the other resource after reaching this service.
    cost=d+error*d*(1-p.max(0))
    other_margin=stock[::-1]-cost
    absolute=order[:2,0];durable=order[:2,2]
    eligible=(other_margin>0)&(d>0)
    priority=pressure+.45*absolute+.35*durable+.2*mix
    if not eligible.any():return np.where(mask,base,-1.e6)
    k=int(np.where(eligible,priority,-1.e4).argmax())
    urgency=pressure[k]
    if urgency<=0:return np.where(mask,base,-1.e6)
    q=base+urgency*mass*(p[:,k]+.16*viable+.08*expert)
    if prefer and proven[:,k].any():
        q+=prefer*urgency*proven[:,k]
    return np.where(mask,q,-1.e6)
