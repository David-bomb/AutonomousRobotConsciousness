"""Lower bounds on the remaining mission through the current and previous readings."""
import ctypes
import numpy as np
from runtime import HERE
fn=ctypes.CDLL(str(HERE/'survival.dll')).admissible
fn.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*11),np.ctypeslib.ndpointer(np.int32)]
fn.restype=None
def admissible(v,pair):
    w=len(v.memory[0]);p=v.position[0]+w*v.position[1];prev=-1
    if v.moved and all(k is not None for k in pair):
        dx,dy=v.last_move.value;prev=p-dx-w*dy
    out=np.zeros((8,6),dtype=np.int32)
    fn(''.join(v.memory).encode('ascii'),w,len(v.memory),p,prev,p+w*v.dy+v.dx,v.fuel,v.health,
       v.fuel_distance,v.repair_distance,*(-1 if z is None else z for z in pair),out)
    return out
