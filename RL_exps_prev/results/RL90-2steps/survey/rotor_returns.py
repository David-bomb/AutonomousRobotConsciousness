"""Physical first-contact costs for two observation-only fixed-target continuations."""
import argparse
import json
import numpy as np
import torch
from atlas_data import DEST
from clone_wave4 import HERE,SOURCE,MOVES,env_for
from loss_frontier import teacher
from maze.grid import destination,locations
from rotor_policy import BACK,ranked,potential

OUT=HERE/"rotor-return-data"


class Contact:
    def __init__(self,env):
        self.grid=env.level.grid
        self.oracle=teacher.Teacher(env.level)
        self.landmarks=tuple(tuple(locations(self.grid,k)) for k in "FR")
        self.goal=env.level.goal
        self.sites={p:k for k in "FRB" for p in locations(self.grid,k)}
        self.lookup={}
        self.rank={}

    def readings(self,p):
        return tuple(self.oracle.distances[k][p] for k in range(2))

    def next(self,p,incoming,k):
        x,y=p
        dx,dy=MOVES[incoming].value
        prev=x-dx,y-dy
        d=self.readings(p)
        if potential(p,d,self.landmarks,k)>potential(prev,self.readings(prev),self.landmarks,k):
            return BACK[incoming]
        key=(p,k)
        if key not in self.rank:
            window=tuple(s[x-1:x+2] for s in self.grid[y-1:y+2])
            self.rank[key]=ranked(p,self.landmarks,self.goal,d,window,k)
        order=self.rank[key]
        return int(order[(order.index(BACK[incoming])+1)%len(order)])

    def rollout(self,p,a,k):
        todo=[]
        while (p,a,k) not in self.lookup:
            todo.append((p,a,k))
            q=destination(self.grid,p,MOVES[a])
            assert q is not None and len(todo)<16*len(self.oracle.edges)
            if q in self.sites:
                length,site=0,q
                break
            p,a=q,self.next(q,a,k)
        else:
            length,site=self.lookup[p,a,k]
        for key in reversed(todo):
            length+=1
            self.lookup[key]=length,site
        return self.lookup[todo[0]] if todo else (length,site)

    def remaining(self,site,leg,fuel,hp,phase):
        if leg>min(fuel,2*hp-phase):return teacher.INF
        if site==self.goal:return leg
        f=100 if self.sites[site]=="F" else fuel-leg
        h=100 if self.sites[site]=="R" else hp-(phase+leg)//2
        if min(f,h)<=0:return teacher.INF
        return min(teacher.INF,leg+self.oracle.remaining(site,f,h,(phase+leg)%2))

    def label(self,p,fuel,hp):
        result=np.full((8,2,6),-1,np.int16)
        for a,m in enumerate(MOVES):
            if destination(self.grid,p,m) is None:continue
            for k in range(2):
                n,site=self.rollout(p,a,k)
                costs=[self.remaining(site,n,fuel,hp,phase) for phase in (0,1)]
                robust=max(costs)<teacher.INF
                arrival=n<=min(fuel,2*hp-1)
                goal=self.sites[site]=="FR"[k] or site==self.goal
                reserve=self.remaining(site,n,fuel-2,hp-1,1)<teacher.INF
                result[a,k]=[robust,min(costs)<teacher.INF,arrival,goal,reserve,min(min(costs),30000)]
        return result


def collect(first,end):
    raw=SOURCE.read_bytes().splitlines()
    assert 0<=first<end<=2400
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    for i in range(first,end):
        path=OUT/f"{i:05}.npz"
        if path.exists():continue
        row=json.loads(raw[i])
        with np.load(DEST/path.name) as z:states=z["state"].copy()
        solver=Contact(env_for(row))
        labels=[]
        for x,y,dx,dy,fd,rd,fuel,hp,*prev in states:
            p=int(x),int(y)
            assert solver.readings(p)==(fd,rd)
            labels.append(solver.label(p,int(fuel),int(hp)))
        tmp=path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,labels=np.array(labels,np.int16),geometry=row["geometry"])
        tmp.replace(path)
        if (i+1-first)%100==0:print(i+1,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("start",type=int)
    ap.add_argument("end",type=int)
    a=ap.parse_args()
    collect(a.start,a.end)
