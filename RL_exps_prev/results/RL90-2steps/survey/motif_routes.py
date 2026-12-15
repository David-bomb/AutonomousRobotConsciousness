"""Navigate provable service or exit routes using only facts implied by the public layout."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from global_atlas import HERE,parent
from composed import late_scores
from policy import MOVES


@lru_cache(1)
def native():
    lib=ct.CDLL(str(HERE/"motif_routes.dll"))
    lib.lattice.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
    lib.lattice.restype=ct.c_int
    lib.lattice_ranges.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS"),
                                  np.ctypeslib.ndpointer(np.int16,flags="C_CONTIGUOUS")]
    lib.lattice_ranges.restype=None
    return lib


@lru_cache(384)
def inferred(memory,goal):
    w=len(memory[0]);h=len(memory);b=ct.create_string_buffer(w*h)
    iterations=native().lattice("".join(memory).encode(),w,h,goal,b)
    if iterations<0:return None
    return b.raw


@lru_cache(384)
def network(memory,goal):
    raw=inferred(memory,goal)
    if raw is None:return None
    w=len(memory[0]);h=len(memory)
    sites=np.array([i for c in b"FR" for i,b in enumerate(raw) if b==c]+[goal],np.int32)
    if len(sites)!=5:return None
    ds=np.empty((5,w*h),np.int16);native().lattice_ranges(raw,w,h,sites,ds)
    return tuple(map(int,sites)),ds


def routes(sites,d,pos,fuel,health,cap,depth):
    # Uncounted intermediate services can only increase remaining supplies.
    def onward(p,f,h,left):
        direct=int(d[4,p])
        if direct<=min(f,h):return direct
        if not left:return 12000
        best=12000
        for j in range(4):
            leg=int(d[j,p])
            if not leg or leg>min(f,h) or leg+int(d[4,sites[j]])>=best:continue
            nf=100 if j<2 else f-leg
            nh=cap if j>=2 else h-leg
            if min(nf,nh)>0:best=min(best,leg+onward(sites[j],nf,nh,left-1))
        return best
    direct=int(d[4,pos])
    if direct<=min(fuel,health):return (4,)
    if not depth:return ()
    costs=[]
    for j in range(4):
        leg=int(d[j,pos]);nf=100 if j<2 else fuel-leg;nh=cap if j>=2 else health-leg
        if leg and leg<=min(fuel,health) and min(nf,nh)>0:
            cost=leg+onward(sites[j],nf,nh,depth-1)
            if cost<12000:costs.append((cost,j))
    shortest=min(costs)[0] if costs else None
    return tuple(j for cost,j in costs if cost==shortest)


def options():
    return [(0,0)]+[(mode,slack) for slack in (-1,2,8) for mode in (1,2,3,4)]


@lru_cache(8192)
def base(v,pair):
    return parent().adjust(v,pair),late_scores(v,pair,1) is not None


@lru_cache(8192)
def route_to(v,mode):
    w=len(v.memory[0]);p=v.position[0]+w*v.position[1];goal=p+v.dx+w*v.dy
    net=network(v.memory,goal)
    if net is None:return (),None,None
    sites,d=net
    hp=v.health if mode in (1,2) else 2*v.health-1
    nodes=routes(sites,d,p,v.fuel,hp,100 if mode in (1,2) else 199,0 if mode==1 else 4)
    return nodes,d,p


def scores(v,pair,config):
    q,late=base(v,pair)
    mode,cut=config
    if not mode:return q,late
    targets,d,p=route_to(v,mode)
    if d is None:return q,late
    if not targets and cut>=0:
        gauges=(v.fuel_distance,v.repair_distance)
        stocks=(v.fuel,2*v.health-1)
        priorities=[stocks[k]-gauges[k] if gauges[k] else 10000 for k in range(2)]
        k=int(np.argmin(priorities))
        if priorities[k]<=cut and priorities[k]>=0:
            # The exact physical gauge and this witnessed route have the same length.
            targets=tuple(j for j in (2*k,2*k+1) if d[j,p]==gauges[k])
    if not targets:return q,late
    w=len(v.memory[0])
    allowed=np.zeros(8,bool)
    for a,m in enumerate(MOVES):
        dx,dy=m.value
        if all(v.window[1+y][1+x] not in "#?" for x,y in ((dx,dy),(dx,0),(0,dy))):
            allowed[a]=any(d[j,p+dx+w*dy]==d[j,p]-1 for j in targets)
    if not allowed.any() or allowed[q.argmax()]:return q,late
    if mode==4 and not late and len(targets)==1 and targets[0]<4 and min(v.fuel,v.health)>30:
        return q,late
    return np.where(allowed,q-q[allowed].max(),-1.e9),late
