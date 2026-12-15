"""Additional post-contact evidence from two compatible training-path hypotheses."""
from functools import lru_cache
import ctypes as ct
import os
if __package__:
    from .service_runtime import SUITE,np
    from .sign import evidence,norm
else:
    from shared import SUITE,np
    from sign import evidence,norm
from spatial_model import SensorImage

@lru_cache(maxsize=1)
def joint_kernel():
    dll=ct.CDLL(str(SUITE/"survey/joint_paths.dll"))
    dll.read_paths.argtypes=[ct.c_char_p]
    if dll.read_paths(os.fsencode(SUITE/"survey/paths.bin"))<=0:raise ValueError("Missing frozen path dictionary")
    ints=np.ctypeslib.ndpointer(np.int32)
    dll.coupled.argtypes=[ct.c_char_p,*([ct.c_int]*4),ints,ints,ints,*([ct.c_int]*3),np.ctypeslib.ndpointer(np.float64)]
    dll.coupled.restype=None;return dll

def joint_value(v,h):
    if __package__:from .options import CAUT
    else:from options import CAUT
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    sites=CAUT.sites(v.memory,(x+v.dx,y+v.dy))[1:].copy()
    now=np.asarray((v.fuel_distance,v.repair_distance),np.int32)
    old=np.asarray([-1 if d is None else d for d in h],np.int32)
    val=np.zeros((8,2,6))
    joint_kernel().coupled("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,sites,now,old,v.fuel,v.health,96,val)
    return val

@lru_cache(maxsize=1)
def original_image():
    return SensorImage(SUITE/"survey/spatial.pt")

@lru_cache(maxsize=1600)
def fields(v,h,k):
    x,l,sure,possible=evidence(v,h,k)
    t=int(k=="F")
    j=joint_value(v,h)[:,t]
    strength=min(1.,j[:,1].sum()/24)
    old=original_image().gradients(v,h)[:,t]
    extra=[old]+[norm(j[:,i],l) for i in (0,1,2,3,4,5)]
    extra.extend((strength*norm(j[:,1]+.65*j[:,2]+.15*j[:,3],l),
                  (.5*old+.5*x[:,0])*float(not np.array_equal(old.argmax(),x[:,0].argmax()))))
    return np.column_stack([x,*extra]).astype(np.float32),l,sure,possible
