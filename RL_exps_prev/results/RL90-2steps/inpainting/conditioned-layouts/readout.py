"""Common full-route summaries and terminal advantage features for all three layout proposals."""
import numpy as np
try:
    from .worlds import rates
except ImportError:
    from worlds import rates

def field(vote,gradient,stats):
    native,robust=rates(vote);times=vote[6:,1:]/np.maximum(vote[6:,:1],1.)
    direction=gradient/max(1,stats[6])
    return np.vstack((native,robust,times,direction))

def comparison(v,q,values,stats,own,alternative):
    a=alternative;b=own;d=values[:,a]-values[:,b]
    sf=(v.fuel-(v.fuel_distance or 0));sr=(2*v.health-(v.repair_distance or 0))
    qgap=float(np.clip(q[b]-q[a],0,50));confidence=min(1.,np.log1p(stats[6])/4)
    count=sum(len(row)-sum(row.count(ch) for ch in "?FR") for row in v.memory)
    # Seven route/target advantages, then only observed context (all controls receive the same formula).
    x=[1.,*d,d[0]*confidence,d[2]*confidence,d[3]*confidence,values[2,a],values[2,b],
       np.tanh(qgap/4),np.tanh(qgap/16),np.clip(sf/12,-1,2),np.clip(sr/20,-1,2),
       np.clip((2*v.health-v.fuel)/45,-2,2),float(v.last_move is None),min(1.,count/26),confidence,
       d[2]*float(sf<=2),d[2]*float(sr<=2),d[5]*float(sf<=2),d[6]*float(sr<=2),
       d[3]*np.tanh(qgap/6),stats[7]/max(1,stats[15])]
    return np.asarray(x,np.float64)
