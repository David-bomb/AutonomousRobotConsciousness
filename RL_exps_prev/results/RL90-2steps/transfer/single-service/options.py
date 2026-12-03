"""Observation-only action fields for leaving a first service or returning to it."""
import ctypes as ct
from functools import lru_cache
from importlib import import_module
if __package__:
    from .service_runtime import HERE,SUITE,MOVES,np,legal,stage
else:
    from shared import HERE,SUITE,MOVES,np,legal,stage
from spatial_model import SensorImage

CAUT=import_module("results.E-0016.prev-two.cautious_policy")
native=ct.CDLL(str(HERE/"routes.dll")).route_fields
ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
native.argtypes=[ct.c_char_p,*([ct.c_int]*3),ints,*([ct.c_int]*4),np.ctypeslib.ndpointer(np.float64)]
native.restype=None
@lru_cache(maxsize=1)
def sensor():
    return SensorImage(SUITE/"survey/spatial-hard.pt")

@lru_cache(maxsize=1024)
def geo(v,k):
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    ids=CAUT.sites(v.memory,(x+v.dx,y+v.dy))
    fields=np.zeros((8,27))
    target=v.repair_distance if k=="F" else v.fuel_distance
    native("".join(v.memory).encode("ascii"),w,len(v.memory),p,ids,0 if k=="F" else 1,
           v.fuel,v.health,target,fields)
    return fields

@lru_cache(maxsize=1024)
def directions(v,hist,k):
    t=1 if k=="F" else 0
    g=geo(v,k)
    feasible=g[:,0]>.5
    raw=CAUT.evidence(v,hist)[:,t]
    prob=sensor().gradients(v,hist)[:,t].copy()
    possible=(raw[:,1]>.5)&feasible
    if possible.any():
        prob[~possible]=0
        if possible.sum()==1:prob[possible]=1.
    certain=(raw[:,0]>.5)&feasible
    prob[certain]=1.
    score=np.clip((g-g[feasible].max(0))/3,-4,0)
    cols=[prob,certain.astype(float),possible.astype(float)]
    for j in (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25):
        cols.append(score[:,j])
    back=tuple(-d for d in v.last_move.value) if v.moved else (0,0)
    cols.extend([np.asarray([m.value==back for m in MOVES]),np.asarray([m.value==(v.last_move.value if v.moved else (0,0)) for m in MOVES])])
    return np.stack(cols,axis=1).astype(np.float32),feasible

def candidates(v,hist,k):
    x,l=directions(v,hist,k)
    f=geo(v,k)
    # Sensor-guided seek, exit-frontier, renewable excursion and hybrid.
    seek=1.9*x[:,0]+.6*x[:,1]+.28*x[:,19]+.18*x[:,25]+.05*x[:,18]
    exit_=.55*x[:,10]+.60*x[:,12]+.15*x[:,14]+.07*x[:,26]
    safe=.65*x[:,15]+.5*x[:,16]+.15*x[:,12]
    home=x[:,4]
    target=v.repair_distance if k=="F" else v.fuel_distance
    stock=2*v.health-1 if k=="F" else v.fuel
    best_goal=-float(f[l,9].max());best_home=-float(f[l,2].max())
    remaining_home=v.fuel if k=="F" else 2*v.health-1
    hold=remaining_home<=best_home+10 and 100-remaining_home>=best_home+8
    if hold and k=="F":
        safe=home
    direct=min(v.fuel,2*v.health-1)>best_goal+4 and best_goal<1.2*target+5
    hybrid=exit_ if direct else seek
    return np.stack((seek,exit_,safe,hybrid),axis=1),l

def select(expert,v,hist,own):
    k=stage(v)
    if not k:return own
    g=geo(v,k);l=g[:,0]>.5
    if -g[l,1].max()<=min(v.fuel,2*v.health-1):return own
    c,_=candidates(v,hist,k)
    idx={"seek":0,"exit":1,"excursion":2,"hybrid":3}[expert]
    q=c[:,idx].copy()
    q[own]+=.10
    return int(np.where(l,q,-1.e8).argmax())

def design(v,hist,own):
    k=stage(v)
    x,l=directions(v,hist,k)
    c,_=candidates(v,hist,k)
    f=geo(v,k)
    amount=(2*v.health-1 if k=="F" else v.fuel)
    d=v.repair_distance if k=="F" else v.fuel_distance
    slack=amount-d
    eff=min(v.fuel,2*v.health-1)
    goal=-f[l,9].max()
    own_mark=(np.arange(8)==own)
    gates=[1.,float(slack<=3),float(slack<=8),np.clip((eff-goal)/20,-1,1),float(v.repair_distance==0 or v.fuel_distance==0)]
    blocks=[x,c,own_mark[:,None]]
    blocks.extend(c*val for val in gates[1:])
    reduced=np.column_stack((x[:,0],x[:,1],x[:,12],x[:,15],x[:,19],own_mark))
    blocks.append(reduced*float(k=="R"))
    blocks.append(reduced*float(k=="F"))
    return np.column_stack(blocks).astype(np.float32),l
