"""Tree-conditioned routes through a final unknown region, with sensor-aware station directions."""
import ctypes
from functools import lru_cache
from pathlib import Path
if __package__:
    from .public_runtime import np,first_policy
    from .route_policy import board,region
else:
    from public_runtime import np,first_policy
    from route_policy import board,region
HERE=Path(__file__).resolve().parent
@lru_cache(1)
def native():
    fn=ctypes.CDLL(str(HERE/"frontiers.dll")).frontier
    fn.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*8),np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")];fn.restype=None;return fn
@lru_cache(4096)
def boundary(v):
    w=len(v.memory[0]);p=v.position[0]+v.position[1]*w;z=np.zeros((8,24))
    native()("".join(v.memory).encode(),w,len(v.memory),p,p+v.dx+w*v.dy,v.fuel,v.health,v.fuel_distance,v.repair_distance,z);return z
@lru_cache(4096)
def sensor(v,h):return first_policy.image().gradients(v,h)
def action(v,h,b,c):
    reg=region(v)
    if reg is None or (reg[0] and not c["safe"]):return b
    sf=v.fuel-v.fuel_distance;sh=2*v.health-1-v.repair_distance;gap=min(sf,sh)
    if gap>c["margin"] or (c["only"] and gap>=0):return b
    z=boundary(v);x,info,mask=board(v,h)
    if mask.sum()<2:return b
    opt=x[:,1]+.35*x[:,0]-.035*x[:,2]
    target=0
    if gap>=0 and c["renew"] and (x[:,12].max()<c["direct"] or info[3]>min(v.fuel,2*v.health)):
        target=1 if sf<=sh else 2
    off=target*8;t=z[:,off:off+8]
    guide=.24*t[:,0]+.24*t[:,1]+.12*t[:,2]-.16*t[:,3]-.12*t[:,4]+.25*t[:,5]+.33*t[:,6]+.11*t[:,7]
    if target==0:
        guide+=c["goal"]*(.7*x[:,6]+.3*x[:,14])
    else:
        k=target-1;guide+=c["goal"]*(.65*sensor(v,h)[:,k]+.35*x[:,4+k]+.4*x[:,17+k])
    guide+=c["joint"]*opt
    a=int(np.where(mask,guide,-1000).argmax());return a if guide[a]-guide[b]>=c["cut"] else b
FRONT={
 "tree-exit":dict(safe=0,margin=0,only=1,renew=0,direct=.65,goal=.55,joint=.25,cut=.18),
 "tree-tight":dict(safe=0,margin=5,only=0,renew=1,direct=.75,goal=.55,joint=.3,cut=.3),
 "tree-goal":dict(safe=0,margin=22,only=0,renew=0,direct=.65,goal=.3,joint=.4,cut=.28),
 "tree-firm":dict(safe=0,margin=13,only=0,renew=1,direct=.65,goal=.75,joint=.6,cut=.65),
 "tree-open":dict(safe=0,margin=30,only=0,renew=1,direct=.8,goal=.7,joint=.5,cut=.24),
 "tree-sensor":dict(safe=1,margin=2,only=0,renew=1,direct=1.01,goal=1.6,joint=.06,cut=.46)}
