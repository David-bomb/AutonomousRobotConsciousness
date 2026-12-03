"""Train-only paired achievable returns from physically reached first-service states."""
import argparse
from collections import deque
from heapq import heappop,heappush
import json
import random
from shared import HERE,MOVES,Status,clone,make_env,rows,pair,legal,stage,truth_kind,encode
from maze.grid import destination

class Topology:
    def __init__(self,e):
        g=e.level.grid
        self.sites={p:c for y,row in enumerate(g) for x,c in enumerate(row) if c in "BFR" for p in [(x,y)]}
        self.edges={(x,y):[(i,q) for i,m in enumerate(MOVES) if (q:=destination(g,(x,y),m)) is not None]
                    for y,row in enumerate(g) for x,c in enumerate(row) if c!="#"}
        self.dist={}
        for site in self.sites:
            ds={site:0};q=deque([site])
            while q:
                p=q.popleft()
                for _,z in self.edges[p]:
                    if z not in ds:ds[z]=ds[p]+1;q.append(z)
            self.dist[site]=ds

    def best(self,e):
        state=(e.position,e.fuel,e.health,e.steps%2)
        todo=[(0,*state,())];seen={}
        while todo:
            t,u,f,h,ph,path=heappop(todo)
            if self.sites.get(u)=="B":return path
            front=seen.setdefault((u,ph),[])
            if any(a>=f and b>=h for a,b in front):continue
            front.append((f,h))
            for s,c in self.sites.items():
                d=self.dist[s][u]
                if d==0 or d>min(f,2*h-ph):continue
                nf=100 if c=="F" else f-d
                nh=100 if c=="R" else h-(d+ph)//2
                if min(nf,nh)>0 or c=="B":
                    heappush(todo,(t+d,s,nf,nh,(d+ph)%2,path+(s,)))
        return ()

    def move(self,e,site):
        return min(self.edges[e.position],key=lambda m:self.dist[site][m[1]])[0]

    def finish(self,e,first):
        e.step(MOVES[first]);acts=[first]
        while e.status is Status.RUNNING:
            plan=self.best(e)
            if plan:site=plan[0]
            else:
                # Keep physically travelling when the admissible return is already zero.
                c="F" if e.fuel<=2*e.health else "R"
                targets=[s for s,k in self.sites.items() if k in ("B",c) and s!=e.position]
                site=min(targets,key=lambda s:self.dist[s][e.position])
            while e.status is Status.RUNNING and e.position!=site:
                a=self.move(e,site);e.step(MOVES[a]);acts.append(a)
            if not plan and e.steps>240:
                # Avoid cycling between mature services when no exit is reachable.
                goal=next(p for p,c in self.sites.items() if c=="B")
                while e.status is Status.RUNNING:
                    a=self.move(e,goal);e.step(MOVES[a]);acts.append(a)
        return encode(e,acts)

def taught(row):
    rng=random.Random(int(row["geometry"][:12],16)^87531)
    e=make_env(row);t=Topology(e)
    k="R" if rng.random()<.74 else "F";other="F" if k=="R" else "R"
    dest=sorted((p for p,c in t.sites.items() if c==k),key=lambda p:t.dist[p][e.position])
    first=dest[0];entry=t.dist[first][e.position]
    opposite=min((s for s,c in t.sites.items() if c==other),key=lambda p:t.dist[p][first])
    d=t.dist[opposite][first]
    # Extra pre-contact moves are real traversals of a safe edge from A and back.
    stock=e.fuel if k=="R" else 2*e.health
    want=rng.choice([0,0,1,2,3,4,7])
    delay=max(0,stock-entry-d-want)//2*2
    delay=min(delay,max(0,min(e.fuel,2*e.health)-entry-1)//2*2)
    wait=[(a,p) for a,p in t.edges[e.position] if p not in t.sites]
    h=(None,None);acts=[]
    def step(a):
        nonlocal h
        h=pair(e.view);e.step(MOVES[a]);acts.append(a)
    if wait and delay:
        a,p=wait[0];rev=next(b for b,q in t.edges[p] if q==e.position)
        for i in range(delay):step(a if i%2==0 else rev)
    while e.status is Status.RUNNING and e.position!=first and not e.refuels and not e.repairs:
        step(t.move(e,first))
    rec=dict(name=row["name"],geometry=row["geometry"],kind=k,first=len(acts),prefix="",branches=[])
    if e.status is not Status.RUNNING or truth_kind(e)!=k or e.position!=first:
        rec["prefix"]="".join(map(str,acts));return rec
    from sign import support
    covered=set()
    while e.status is Status.RUNNING and truth_kind(e)==k and len(rec["branches"])<5:
        v=e.view;l=legal(v)
        if l.sum()>=2 and stage(v)==k and e.position not in covered:
            covered.add(e.position)
            _,_,sure,possible=support(v,h,k)
            if (not sure.any() and possible.sum()>=2) or (l.sum()>=3 and rng.random()<.14):
                results={str(a):t.finish(clone(e),a) for a in range(8) if l[a]}
                rec["branches"].append(dict(step=e.steps,outcomes=results))
        dists=e._lengths[other]
        downhill=[(a,q) for a,q in t.edges[e.position] if dists[q]<dists[e.position]]
        if not downhill:break
        step(rng.choice(downhill)[0])
    rec["prefix"]="".join(map(str,acts))
    return rec

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("n",type=int);ap.add_argument("--output",default="teacher-branches.jsonl")
    a=ap.parse_args();p=HERE/a.output
    bank,_=rows("large")
    done={json.loads(line)["geometry"] for line in p.read_bytes().splitlines()} if p.exists() else set()
    with p.open("a",encoding="utf8") as out:
        for row in bank[:a.n]:
            if row["geometry"] in done:continue
            r=taught(row);out.write(json.dumps(r,separators=(",",":"))+"\n");out.flush();done.add(row["geometry"])
            if len(done)%100==0:print("physics",len(done),flush=True)
