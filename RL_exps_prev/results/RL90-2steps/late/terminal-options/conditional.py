"""Condition candidate continuations on the public memory, distances and generator constraints."""
import ctypes
from functools import lru_cache
from pathlib import Path
if __package__:
    from .public_runtime import np
    from .route_policy import region,board
    from .front import boundary
else:
    from public_runtime import np
    from route_policy import region,board
    from front import boundary

@lru_cache(1)
def native():
    f=ctypes.CDLL(str(Path(__file__).with_name('conditional.dll'))).conditional
    f.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*11),np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')];f.restype=None;return f

@lru_cache(4096)
def posterior(v,h):
    w=len(v.memory[0]);p=v.position[0]+w*v.position[1];dx,dy=v.last_move.value if v.last_move and v.moved else (0,0)
    result=np.zeros((8,10));native()(''.join(v.memory).encode(),w,len(v.memory),p,p+v.dx+w*v.dy,p-dx-dy*w if v.last_move else -1,
       v.fuel,v.health,v.fuel_distance,v.repair_distance,-1 if h[0] is None else h[0],-1 if h[1] is None else h[1],result)
    return result

MENU={}
for name,gap,cut,renew,mix in [('direct',-1,.22,0,.76),('firm',-1,.44,0,.84),('near',4,.33,0,.68),('far',16,.30,0,.80),
                              ('service',5,.44,1,.64),('servicefirm',12,.64,1,.78),('commit',30,.55,0,.92),('blend',0,.24,0,.42)]:
    MENU['sample-'+name]=dict(type='conditional',gap=gap,cut=cut,renew=renew,mix=mix)

def action(v,h,b,c):
    reg=region(v);sf=v.fuel-v.fuel_distance;sh=2*v.health-1-v.repair_distance;gap=min(sf,sh)
    if reg is None or reg[0] or gap>c['gap']:return b
    x,info,legal=board(v,h)
    if legal.sum()<2:return b
    pp=posterior(v,h);fr=boundary(v);target=0
    if c['renew'] and gap>=0 and pp[:,3].max()<.60:target=1 if sf<=sh else 2
    t=fr[:,target*8:target*8+8];fg=.22*t[:,0]+.22*t[:,1]+.21*t[:,5]+.32*t[:,6]-.13*t[:,3]
    if target:pg=pp[:,3+target]+.35*x[:,16+target]
    else:pg=.67*pp[:,0]-.16*pp[:,1]+.20*pp[:,2]+.10*pp[:,7]+.10*pp[:,6]
    a_scores=c['mix']*pg+(1-c['mix'])*fg;a=int(np.where(legal,a_scores,-100).argmax())
    return a if a_scores[a]-a_scores[b]>=c['cut'] else b
