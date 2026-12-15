"""Compare plans.dll with explicit paths and direct resource accounting."""
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

ROOT=Path("C:/Users/David/University/Diplom")
sys.path[:0]=[str(ROOT/"results/E-0051"),str(ROOT/"results/E-0018"),str(ROOT)]
from maze.grid import destination
from policy import MOVES, BlindView
from policy_impl import requirements


def survives(symbols, fuel, health, phase):
    for step, symbol in enumerate(symbols,1):
        fuel-=1
        health-=int((step+phase)%2==0)
        if symbol==1:
            fuel=100
        if symbol==2:
            health=100
        if symbol==3:
            return True
        if min(fuel,health)<=0:
            return False
    return False


def main():
    rng=np.random.default_rng(51107)
    stats=Counter()
    h,w=7,9
    start=(1,3)
    for rep in range(10):
        inds=rng.choice([i for i in range(w*h) if i!=start[1]*w+start[0]],7,replace=False)
        points=[(int(i%w),int(i//w)) for i in inds]
        types={p:k for p,k in zip(points,(3,1,1,2,2,1,2))}
        sites=inds[:5].astype(np.int32)
        pub=np.zeros((10,h,w),np.float32)
        for (x,y),k in types.items():
            if k in (1,2):
                pub[k+2,y,x]=1
        maps=rng.random((8,h,w))>.24
        for x,y in [*points,start]:
            maps[:,y,x]=True
        grids=[tuple("".join("." if val else "#" for val in row) for row in m) for m in maps]
        goal=points[0]
        view=BlindView(tuple("?"*w for _ in range(h)),("...","...","..."),start,
                       goal[0]-start[0],goal[1]-start[1],None,None,None,None)
        orders=np.array([(0,-1,-1),(1,0,-1),(3,0,-1),(1,3,0),(4,2,0)],np.int32)

        @lru_cache(maxsize=None)
        def distance(idx, target):
            ds={target:0}
            q=deque([target])
            while q:
                pos=q.popleft()
                for move in MOVES:
                    dest=destination(grids[idx],pos,move)
                    if dest is not None and dest not in ds:
                        ds[dest]=ds[pos]+1
                        q.append(dest)
            return ds

        def symbols(plan, action, selector):
            route=[]
            pos=destination(grids[selector[0]],start,MOVES[action])
            if pos is None:
                return route,1,False
            route.append(types.get(pos,0))
            for leg,site in enumerate(plan):
                if pos==goal:
                    return route,0,bool(leg==0 and site!=0)
                target=points[site]
                idx=selector[leg]
                ds=distance(idx,target)
                if pos not in ds:
                    return route,leg+1,False
                while pos!=target:
                    pos=next(dst for mv in MOVES if (dst:=destination(grids[idx],pos,mv)) is not None
                             and ds.get(dst,-1)==ds[pos]-1)
                    route.append(types.get(pos,0))
                    if pos==goal:
                        return route,0,bool(site!=0)
            raise AssertionError("all plans finish at B")

        idx=rng.integers(0,8,size=8)
        for mode,selector in (("joint",np.stack([idx]*3,1)),("mixed",np.stack([idx,rng.permutation(idx),rng.permutation(idx)],1))):
            out=requirements(view,pub,maps,sites,orders,selector)
            for k,chosen in enumerate(selector.tolist()):
                for order,plan in enumerate(orders):
                    for a in range(8):
                        seq,fail,early=symbols([int(i) for i in plan if i>=0],a,chosen)
                        length,fmin,h0,h1,fl,e=map(int,out[k,order,a])
                        assert (fl,e,length)==(fail,int(early),-1 if fail else len(seq))
                        stats[mode]+=1
                        stats["early_B"]+=int(early)
                        if fail:
                            stats["missing_leg"]+=1
                            continue
                        if any(v in (1,2) for v in seq):
                            stats["routes_with_service"]+=1
                        for phase,minimum in enumerate((h0,h1)):
                            for fuel,health in ((1,1),(max(1,fmin-1),100),(fmin,minimum),(100,max(1,minimum-1)),(100,100)):
                                assert survives(seq,fuel,health,phase)==(fuel>=fmin and health>=minimum)
                                stats["resource_checks"]+=1
    print(dict(stats))


if __name__=="__main__":
    main()
