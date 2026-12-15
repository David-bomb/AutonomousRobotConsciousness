"""Independent breadth-first shortest finish in position, fuel, health and wear phase."""
from collections import deque,Counter
from common import HERE,write
from worlds import fastest
import random
import numpy as np

DXY=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
INF=16000
def neighbors(grid):
    free={(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c!="#"}
    return {p:[(p[0]+dx,p[1]+dy) if (p[0]+dx,p[1]+dy) in free and (p[0]+dx,p[1]) in free and (p[0],p[1]+dy) in free else None for dx,dy in DXY] for p in free}

def brute(grid,p,stock,phase,capacity):
    graph=neighbors(grid);goal=next(q for q in graph if grid[q[1]][q[0]]=="B")
    def transition(s,a):
        p,f,h,t=s;q=graph[p][a];moved=q is not None;q=q if moved else p;c=grid[q[1]][q[0]]
        return q,capacity if moved and c=="F" else f-1,capacity if moved and c=="R" else h-t,1-t
    result=np.full(8,INF,int)
    for a,q in enumerate(graph[p]):
        if q is None:continue
        initial=transition((p,*stock,phase),a);queue=deque([(initial,1)]);seen={initial}
        while queue:
            state,t=queue.popleft()
            if state[0]==goal:result[a]=t;break
            if min(state[1:3])<=0:continue
            for b in range(8):
                nextstate=transition(state,b)
                if nextstate not in seen:seen.add(nextstate);queue.append((nextstate,t+1))
    return result

def main():
    rng=random.Random(671231);counts=Counter()
    for i in range(80):
        w,h=rng.choice((5,6,7)),rng.choice((5,6,7));cells=[(x,y) for y in range(1,h-1) for x in range(1,w-1)]
        sites=rng.sample(cells,6);grid=[["#"]*w for _ in range(h)]
        for x,y in cells:grid[y][x]="." if rng.random()<.76 else "#"
        for (x,y),s in zip(sites,"FFRRBA"):grid[y][x]=s
        grid=["".join(r) for r in grid];p=sites[-1];cap=rng.choice((4,5,6,7));stock=(rng.randint(1,cap),rng.randint(1,cap))
        for phase in range(2):
            actual=fastest(grid,p,stock,phase,cap);independent=brute(grid,p,stock,phase,cap)
            assert np.array_equal(actual,independent),(grid,p,stock,phase,actual.tolist(),independent.tolist())
            counts["action_queries"]+=8;counts["reachable_first_actions"]+=int((actual<INF).sum());counts["unreachable_first_actions"]+=int((actual==INF).sum())
        counts["maps"]+=1
    write(HERE/"fastest-audit.json",dict(counts=counts,seed=671231));print("fastest check",counts,flush=True)
if __name__=="__main__":main()
