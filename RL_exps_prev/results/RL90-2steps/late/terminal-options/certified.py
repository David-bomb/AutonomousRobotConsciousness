"""Intervene when a baseline move cannot finish, or a learned reserve margin rules it out."""
import ctypes
from functools import lru_cache
from pathlib import Path
if __package__:
    from .public_runtime import MOVES,np
    from .route_policy import region
    from .option_actor import prediction
else:
    from public_runtime import MOVES,np
    from route_policy import region
    from option_actor import prediction

@lru_cache(1)
def native():
    fn=ctypes.CDLL(str(Path(__file__).with_name('proof.dll'))).retained
    fn.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*11),np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')];fn.restype=None;return fn

@lru_cache(4096)
def bounds(v,h):
    w=len(v.memory[0]);p=v.position[0]+v.position[1]*w;dx,dy=v.last_move.value if v.last_move and v.moved else (0,0);out=np.zeros((8,12),np.int32)
    native()(''.join(v.memory).encode(),w,len(v.memory),p,p+v.dx+v.dy*w,p-dx-dy*w if v.last_move else -1,v.fuel,v.health,
             v.fuel_distance,v.repair_distance,-1 if h[0] is None else h[0],-1 if h[1] is None else h[1],out);return out

MENU={}
for name,depth,mix,cut in [('strict',1,.55,0),('plus1',2,.55,0),('plus2',3,.55,.05),('plus4',4,.60,.09),('plus8',5,.65,.14),
                          ('plus12',6,.65,.23),('consensus',4,.50,.36),('hybrid',4,.27,.18)]:
    MENU['proof-'+name]=dict(type='proof',depth=depth,mix=mix,cut=cut)

def action(v,h,b,c):
    if min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>14 or region(v) is None:return b
    z=bounds(v,h);dep=c['depth'];possible=z[:,dep].astype(bool)
    if possible[b] or not possible.any():return b
    if possible.sum()==1 and z[b,1]==0:return int(possible.argmax())
    t=prediction(v,h,b,'teacher-head.pt');q=prediction(v,h,b,'hybrid-head.pt')
    score=c['mix']*(.56*t[:,0]+.44*t[:,1])+(1-c['mix'])*q[:,0];a=int(np.where(possible,score,-1e5).argmax())
    return a if not z[b,1] or score[a]-score[b]>=c['cut'] else b
