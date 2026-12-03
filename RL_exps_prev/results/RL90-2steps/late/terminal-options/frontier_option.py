"""Keep a consistent physical objective when ranking whole routes to an observation frontier."""
from functools import lru_cache
from pathlib import Path
import json
if __package__:
    from .public_runtime import np,fields
    from .route_policy import region
else:
    from public_runtime import np,fields
    from route_policy import region

MENU={}
for name,cols,gap in [('tail',[6,13],20),('feasible',[7,8],20),('fuel',[9,11,12],20),('fast',[10,6],20),('strictfuel',[9,11,12],0),
    ('stricttail',[6,13],0),('stock',[12],7),('near',[10],7),('exit',[7],7),('strong',[13],7),('latefuel',[11],0),('lateexit',[8],0)]:
    weight=np.zeros(9);weight[0]=.14
    for ix,col in enumerate(cols):weight[col-5]+=1/(.75+ix)
    MENU['frontier-'+name]=dict(type='frontier',weights=weight.tolist(),gap=gap)

@lru_cache(4096)
def options(v):
    x,s=fields(v,True);return x[:,5:14]

def action(v,h,b,c):
    if min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>c['gap']:return b
    reg=region(v)
    if reg is None or reg[0]:return b
    x=options(v);scores=x@np.asarray(c['weights']);a=int(scores.argmax())
    return a if scores[a]>scores[b]+.05 else b
