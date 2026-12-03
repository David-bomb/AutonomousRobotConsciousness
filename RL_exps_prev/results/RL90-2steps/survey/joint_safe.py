"""Reject an ordinary action only if every generator relaxation proves it loses compulsory fuel."""
from functools import lru_cache
import numpy as np
from generator_query import query
from first_refuel import no_prior_fuel
from mixed_worlds import estimates
from global_atlas import parent
from maze.interface import Move
from maze.grid import destination

MOVES=tuple(Move)
@lru_cache(4096)
def decision(v,pair):
    q=parent().adjust(v,pair);own=int(q.argmax())
    fd,rd=v.fuel_distance,v.repair_distance;gap=v.fuel-fd
    if not(0<fd<=20 and rd<=28 and gap in (0,1)):return own,"inactive"
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()<2 or not legal[own] or not no_prior_fuel(v.memory,v.position,v.fuel):return own,"inactive"
    ordinary,_=estimates(v,pair,32);draw=ordinary[1,own]
    if draw[0] and draw[1]+(draw[2] if gap else 0)>0:return own,"abstain-sample"
    w=len(v.memory[0]);p=v.position[1]*w+v.position[0];raw="".join(v.memory).encode()
    dx,dy=v.last_move.value if v.moved else (0,0)
    previous=p-dx-w*dy;goal=p+v.dx+w*v.dy
    old=tuple(-1 if d is None else d for d in pair)
    def permitted(a):
        ax,ay=MOVES[a].value;target=p+ax+w*ay
        for kind in ("loops","tree","rooms"):
            result,_,_=query(raw,w,len(v.memory),p,previous,goal,fd,rd,*old,target,v.fuel-1,kind,100000)
            if result!="unsat":return True
        return False
    if permitted(own):return own,"unproved"
    for a in np.argsort(-q,kind="stable"):
        if a!=own and legal[a] and permitted(int(a)):return int(a),"certified"
    return own,"all-excluded"
