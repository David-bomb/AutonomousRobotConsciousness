"""Generator-pair reconstruction and physical early training prefixes. Never imported by the driver."""
import ctypes as ct
from collections import Counter
import json
import sys
import time
import numpy as np
import station_policy as pol
from station_banks import HERE,GEN,rows,put,sha
from maze.environment import Environment,Status
from maze.levels import Level
from maze.grid import destination

SEED=6191703
NATIVE=ct.CDLL(str(pol.MARG/"margin_teacher.dll"))
NATIVE.setup.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]
NATIVE.finish.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int16)]
NATIVE.finish.restype=None
SETS=HERE/"samples"
CHUNK=50


def level(r):return Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))


class Hidden:
    def __init__(self,row):
        grid=row["grid"]
        self.w=len(grid[0]);n=self.w*len(grid)
        bb="".join(grid);start=bb.index("A");goal=bb.index("B")
        self.points=np.array([i for mark in "FR" for i,c in enumerate(bb) if c==mark],np.int32)
        assert len(self.points)==4
        graph=GEN.graph(grid)
        self.next=np.full((n,8),-1,np.int32)
        for (x,y),ns in graph.items():
            p=x+self.w*y
            for a,(dx,dy) in enumerate(GEN.STEPS):
                if (x+dx,y+dy) in ns:self.next[p,a]=p+dx+self.w*dy
        def dist(p):
            v=np.full(n,9999,np.int16)
            for (x,y),d in GEN.lengths(graph,(int(p)%self.w,int(p)//self.w)).items():v[x+self.w*y]=d
            return v
        self.d=np.stack([dist(p) for p in self.points]);ds=dist(start);dg=dist(goal)
        direct=int(ds[goal]);assert direct==row["direct"]
        fuel,health=row["fuel"],row["health"];assert fuel!=health
        order=int(fuel>health);m1=row["first_witness_margin"];m2=row["second_witness_margin"]
        d1=min(fuel,health)-m1;d12=max(fuel,health)-d1-m2
        self.compat=np.zeros(8,bool);self.distances_only=np.zeros(8,bool)
        for f in range(2):
            for r in range(2):
                j,k=(2+r,f) if order else (f,2+r)
                first,second=self.points[[j,k]];index=4*order+2*f+r
                if ds[first]!=d1 or self.d[j,second]!=d12:continue
                self.distances_only[index]=True
                decoys=[self.points[f^1],self.points[2+(r^1)]]
                if (4<=d1<=min(27,direct//2) and d1+dg[first]>=direct+2 and 4<=d12<=43 and
                    d1+d12+m2<min(direct,100) and d12+dg[second]<=99 and dg[second]<=93 and
                    ds[second]+dg[second]>=direct and d1+ d12+dg[second]>=row["optimum"] and
                    all(ds[p]>=4 and ds[p]+dg[p]>direct for p in decoys)):
                    self.compat[index]=True
        assert self.compat.any(),row["name"]
        self.initial=(int(start),int(goal),order,d1,d12)
        self.order=order
        assert NATIVE.setup(bb.encode(),self.w,len(grid))==0

    def targets(self,e):
        p=e.position[0]+self.w*e.position[1];q=self.next[p];legal=q>=0
        ps=q.clip(0);current=self.d[:,p]
        next_d=self.d[:,ps].T
        change=1+next_d-current
        nearest=1+next_d.reshape(8,2,2).min(2)-current.reshape(2,2).min(1)
        change[~legal]=1;nearest[~legal]=1
        cost=np.empty((8,5),np.int16)
        NATIVE.finish(p,e.fuel,e.health,e.steps,cost)
        full=cost.min(1);good=full<9999
        quality=np.where(good,np.exp(-(full-full.min()).clip(0,80)/4.),0)
        common=np.stack([good,(cost[:,:2]<9999).any(1),(cost[:,2:4]<9999).any(1),quality],axis=1)
        return change.astype(np.uint8),nearest.astype(np.uint8),common,cost


def collect_map(index,row,bag,split):
    l=level(row);h=Hidden(row);rng=np.random.default_rng(SEED+index+(100000 if split=="validation" else 0))
    visited=set();traces=[]
    true_idx=int(rng.choice(np.flatnonzero(h.compat)));f,r=divmod(true_idx%4,2);r+=2
    for walk in range(2):
        e=Environment(l,health_period=2);pair=(None,None);actions=bytearray();seen=0
        # Include original witness order, reversed F-first routes and ordinary baseline trajectories.
        mode=((index+walk)%4 if walk==0 else 4 if index%7==0 else (index+2)%4)
        site=(f if mode in (0,2) else r) if mode!=3 else (r if h.order else f)
        while e.status is Status.RUNNING and not(e.refuels or e.repairs) and e.steps<57:
            v=e.view;p=e.position[0]+h.w*e.position[1];nxt=h.next[p];legal=nxt>=0
            if (e.steps<3 or e.steps%3==0) and (v,pair) not in visited:
                visited.add((v,pair));seen+=1;im,sc,perm,x,m=pol.features(v,pair)
                direct,near,common,cost=h.targets(e)
                assert np.array_equal(legal,m)
                for k,val in (("im",im),("sc",sc.astype(np.float16)),("perm",perm.astype(np.uint8)),
                        ("x",x.astype(np.float16)),("m",m),("d",direct),("near",near),("common",common.astype(np.float16))):
                    bag[k].append(val)
            if mode==4:
                a=int(pol.reference(v,pair).argmax())
            else:
                dest=site
                if mode==2:dest=int(h.d[:2,p].argmin())  # ordinary nearest F
                scores=-h.d[dest,nxt.clip(0)].astype(float)+rng.uniform(0,.8,8)
                if v.moved:scores-=.15*(pol.MOV==-np.array(v.last_move.value)).all(1)
                if rng.random()<.13:
                    a=int(rng.choice(np.flatnonzero(legal)))
                else:a=int(np.where(legal,scores,-1e5).argmax())
            actions.append(a);pair=(v.fuel_distance,v.repair_distance);e.step(pol.MOVES[a])
        traces.append(dict(mode=mode,actions=actions.hex(),states=seen,status=e.status.name,final=[*e.position,e.fuel,e.health]))
    pol.features.cache_clear();pol.reference.cache_clear();pol.margin.observation.cache_clear()
    return dict(name=row["name"],geometry=row["geometry"],compatible=np.flatnonzero(h.compat).tolist(),
        distance_equalities=np.flatnonzero(h.distances_only).tolist(),first_type="R" if h.order else "F",
        dA1=h.initial[3],d12=h.initial[4],states=len(visited),routes=traces)


def main():
    import torch
    torch.set_num_threads(1)
    SETS.mkdir(exist_ok=True);begin=time.monotonic()
    for split in ("fit","validation"):
        bank=rows(split)
        for off in range(0,len(bank),CHUNK):
            target=SETS/f"{split}-{off:04}.npz";meta=target.with_suffix(".json")
            if meta.is_file():
                assert sha(target)==json.loads(meta.read_bytes())["sha256"]
                continue
            bag={k:[] for k in ("im","sc","perm","x","m","d","near","common")}
            cases=[collect_map(i,bank[i],bag,split) for i in range(off,min(off+CHUNK,len(bank)))]
            with target.open("wb") as f:np.savez_compressed(f,**{k:np.asarray(v) for k,v in bag.items()})
            put(meta,dict(shard=target.name,sha256=sha(target),maps=cases,states=len(bag["m"])))
            if (off+CHUNK)%250==0 or not off:print("collected",split,off+len(cases),round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":main()
