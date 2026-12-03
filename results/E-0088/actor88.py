"""Conditional road samples and a physical policy with a single BlindView argument."""
import hashlib
from functools import lru_cache
import sys
from grammar88 import HERE,draw,paths,np
sys.path.insert(0,str(HERE.parent/"E-0073"))
from actor73 import BlindView,Head,MOVES,fixed,guarded,load_head,sha,torch
ROOT=HERE.parents[1]
def fresh():
    torch.manual_seed(8802)
    return Head().eval()
BITS=np.array([[(mask>>i)&1 for i in range(8)] for mask in range(256)],dtype=float)
BITS/=np.maximum(1,BITS.sum(1,keepdims=True))

def observations(v):
    h,w=len(v.memory),len(v.memory[0]);px,py=v.position
    pos=py*w+px;goal=(py+v.dy)*w+px+v.dx
    raw=np.frombuffer("".join(v.memory).encode(),dtype=np.uint8).reshape(h,w)
    obs=np.where(raw==ord("?"),0,np.where(raw==ord("#"),1,2)).astype(np.uint8)
    obs.flat[[pos,goal]]=2
    sites=tuple(np.flatnonzero(raw.ravel()==ord(c)) for c in "FR")
    return obs,sites,pos,goal

def readings_mask(dist,sites,readings):
    good=np.ones(len(dist),bool)
    for indices,val in zip(sites,readings):
        if not len(indices):
            good &= val is None
        else:
            d=dist[:,indices];m=np.where(d<0,32767,d).min(axis=1)
            good &= (m==32767 if val is None else m==val)
    return good

class Policy:
    def __init__(self,head,arm):
        if arm not in ("I","J","G05"):raise ValueError(arm)
        self.head,self.arm=head,arm
        self.guard=guarded.GuardedPolicy(fixed())
        self.cloud=lru_cache(maxsize=3)(self._cloud)
        self.encode=lru_cache(maxsize=128)(self._encode)
    def _cloud(self,h,w,cells):
        obs=np.frombuffer(cells,np.uint8).reshape(h,w)
        seed=int.from_bytes(hashlib.sha256(np.asarray([h,w],dtype="<i4").tobytes()+cells).digest()[:8],"little")
        return draw(obs,self.arm,seed)
    def snapshot(self,v,target):
        obs,sites,pos,goal=observations(v)
        arr,diag=self.cloud(*obs.shape,obs.tobytes());d=dict(diag)
        d.update(drawn=0,connected=0,sensor=0,n=0)
        if arr is None:return None,None,None,None,d
        dist,first,conn=paths(arr,pos)
        ok=conn & readings_mask(dist,sites,(v.fuel_distance,v.repair_distance))
        eligible=ok & (dist[:,target]>0)
        d.update(drawn=len(arr),connected=int(conn.sum()),sensor=int(ok.sum()),n=int(eligible.sum()),
                 reason="sample" if eligible.any() else "at_target" if pos==target else "no_samples")
        votes=BITS[first[eligible,target]].mean(0) if eligible.any() else None
        return votes,arr[ok],dist[ok],sites,d
    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("BlindView required")
        x,prior,_,target=self.guard.inputs(v);target=int(target)
        logits=fixed()(torch.from_numpy(x),torch.from_numpy(prior)).numpy().astype(np.float64)
        pg=np.exp(logits-logits.max());pg/=pg.sum();g=int(logits.argmax())
        m=None;d=dict(reason="baseline",n=0)
        if self.arm!="G05":m,_,_,_,d=self.snapshot(v,target)
        prop=np.zeros(8) if m is None else m
        mixed=np.zeros(8);mixed[g]=1
        if m is not None:
            lam=.70*d["n"]/(d["n"]+2);mixed=(1-lam)*pg+lam*prop
        feasible=mixed>0;base=np.full(8,-10000.,np.float32);base[feasible]=np.log(mixed[feasible])
        ent=-float(prop[prop>0]@np.log(prop[prop>0]))
        features=np.column_stack([pg,prop,pg==pg.max(),np.full(8,d["n"]/16),
                 np.full(8,prop.max()),np.full(8,ent),np.arange(8)>=4,np.full(8,m is not None)]).astype(np.float32)
        d.update(g=g,support=int(feasible.sum()))
        return features,base,target,d
    @torch.no_grad()
    def __call__(self,v):
        x,b,_,_=self.encode(v)
        return MOVES[int(self.head(torch.from_numpy(x),torch.from_numpy(b)).argmax())]

def load_policy(weights_path):
    torch.set_num_threads(1)
    return Policy(load_head(weights_path),"J")

