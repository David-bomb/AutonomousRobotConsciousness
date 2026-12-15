"""An upper bound on finishing before the unrefilled resource is exhausted."""
import ctypes as ct
from functools import lru_cache
if __package__:
    from .service_runtime import HERE,np
    from .options import CAUT,ints
else:
    from shared import HERE,np
    from options import CAUT,ints

@lru_cache(maxsize=1)
def kernel():
    k=ct.CDLL(str(HERE/"feasible.dll")).viable_paths
    k.argtypes=[ct.c_char_p,*([ct.c_int]*4),ints,*([ct.c_int]*4),ints]
    k.restype=None;return k

@lru_cache(maxsize=640)
def masks(v,h,k):
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0);target=int(k=="F")
    d=(v.fuel_distance,v.repair_distance)[target];stock=2*v.health if target else v.fuel
    ids=CAUT.sites(v.memory,(x+v.dx,y+v.dy))
    z=np.zeros((8,5),np.int32)
    kernel()("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,ids,target,d,
             -1 if h[target] is None else h[target],stock,z)
    possible=(z[:,0]>0)&((z[:,4]<=stock)|(z[:,1:4].sum(1)>0))
    return possible,z
