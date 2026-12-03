"""Post-service direction likelihood conditional on both sides of the previous move."""
import ctypes as ct
from functools import lru_cache
if __package__:
    from .service_runtime import HERE,MOVES,np,stage,legal
    from .options import CAUT,directions,ints
else:
    from shared import HERE,MOVES,np,stage,legal
    from options import CAUT,directions,ints

@lru_cache(maxsize=1)
def kernel():
    f=ct.CDLL(str(HERE/"route_sign.dll")).path_sign
    f.argtypes=[ct.c_char_p,*([ct.c_int]*4),ints,*([ct.c_int]*3),np.ctypeslib.ndpointer(np.float64)]
    f.restype=None
    return f

def norm(q,l):
    q=np.asarray(q,float).copy()
    q[~l]=0.
    return q/max(1.e-7,float(q.max()))

@lru_cache(maxsize=2400)
def support(v,h,k):
    l=legal(v);raw=CAUT.evidence(v,h)[:,int(k=="F")]
    sure=(raw[:,0]>.5)&l;possible=(raw[:,1]>.5)&l
    if possible.sum()==1:sure|=possible
    return l,raw,sure,possible

@lru_cache(maxsize=2400)
def evidence(v,h,k):
    target=int(k=="F");xy=v.position;w=len(v.memory[0]);p=xy[1]*w+xy[0]
    dx,dy=v.last_move.value if v.moved else (0,0)
    d=(v.fuel_distance,v.repair_distance)[target]
    ids=CAUT.sites(v.memory,(xy[0]+v.dx,xy[1]+v.dy))
    out=np.zeros((8,4))
    kernel()("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,ids,target,d,-1 if h[target] is None else h[target],out)
    simple,l=directions(v,h,k)
    from runtime import frozen_posteriors
    mask,_,_,_,grad=frozen_posteriors(v,h)
    assert np.array_equal(l,mask)
    _,raw,sure,possible=support(v,h,k)
    fields=[simple[:,0],np.asarray(grad)[:,target],sure,possible]
    fields.extend(out.T)
    fields.extend(norm(raw[:,i],l) for i in (2,5,8,9,11,13,15))
    # Unknown even/even cells are treated differently by the dense and thin graph.
    # Their relative weight can depend on already confirmed open room intersections.
    rooms=sum(row[x] in ".BFR" for row in v.memory[2:-1:2] for x in range(2,len(row)-1,2))
    fields.extend(c*float(rooms>=2) for c in out.T)
    fields.extend((simple[:,29],simple[:,28]))
    a=np.column_stack(fields).astype(np.float32)
    return a,l,sure,possible

def select(model,v,h,own):
    k=stage(v)
    if not k or k not in model["kinds"]:return own
    if model.get("require_proof"):
        if __package__:from .contact import proof_positions
        else:from contact import proof_positions
        if v.position not in proof_positions(v.memory,k):return own
    target=int(k=="F")
    stock=v.fuel if k=="R" else 2*v.health-1
    d=(v.fuel_distance,v.repair_distance)[target]
    if d<=0 or not 0<=stock-d<=model["slack"]:return own
    l,raw,sure,possible=support(v,h,k)
    if l.sum()<2:return own
    if model.get("certify",False) and sure.any():
        if sure[own]:return own
    if model.get("protect_late"):
        from runtime import late
        if late().decide(v,h) is not None:return own
    viable=None
    if model.get("only_proven"):
        if __package__:from .feasible import masks
        else:from feasible import masks
        viable,_=masks(v,h,k)
        if viable[own] or not viable.any():return own
    if model.get("certify",False) and sure.sum()==1 and (viable is None or viable[sure].all()):
        return int(sure.argmax())
    if model.get("more"):
        if __package__:from .sign_more import fields
        else:from sign_more import fields
        x,l,sure,possible=fields(v,h,k)
    else:x,l,sure,possible=evidence(v,h,k)
    q=x@np.asarray(model["coef"],dtype=np.float32)
    if "head" in model:
        if __package__:from .latent import residual
        else:from latent import residual
        q=q+residual(model,v,h,k)
    q[own]+=model["threshold"]
    allowed=(possible if possible.any() else l) if viable is None else viable
    if model.get("certify",False) and (sure&allowed).any():allowed=sure&allowed
    return int(np.where(allowed,q,-1.e8).argmax())
