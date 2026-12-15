"""Physical F-to-B and F-to-R comparisons on a disjoint slice of training geometries."""
import argparse
from collections import deque
import json
import random
from shared import HERE,MOVES,Status,clone,make_env,rows,pair,truth_kind,encode
from teacher import Topology

class FuelOnly(Topology):
    def __init__(self,top,allowed="F"):
        self.sites={p:k for p,k in top.sites.items() if k in (allowed,"B")}
        blocked=set(top.sites)-set(self.sites)
        self.edges={p:[(i,q) for i,q in edges if q not in blocked] for p,edges in top.edges.items() if p not in blocked}
        self.dist={}
        for s in self.sites:
            d={p:10000 for p in top.edges};d[s]=0;q=deque([s])
            while q:
                u=q.popleft()
                for _,v in self.edges[u]:
                    if d[v]>d[u]+1:d[v]=d[u]+1;q.append(v)
            self.dist[s]=d

    def branch(self,e,a,top):
        before=clone(e);e.step(MOVES[a]);acts=[a]
        goal=e.level.goal
        plan=self.best(e) if not e.repairs and e.status is Status.RUNNING else ()
        if e.status is Status.RUNNING and not plan:
            t=top.finish(before,a)
        else:
            for site in plan:
                while e.position!=site and e.status is Status.RUNNING:
                    act=self.move(e,site);e.step(MOVES[act]);acts.append(act)
            t=encode(e,acts)
        assert t["status"]!="RUNNING"
        t["only_f_success"]=t["status"]=="SUCCESS" and t["repairs"]==0
        return t

def record(row):
    rng=random.Random(int(row["geometry"][-12:],16)^2297)
    env=make_env(row);top=Topology(env);single=FuelOnly(top);prefix=[]
    f=min((p for p,c in top.sites.items() if c=="F"),key=lambda p:top.dist[p][env.position])
    while env.status is Status.RUNNING and not (env.repairs or env.refuels):
        a=top.move(env,f);env.step(MOVES[a]);prefix.append(a)
    rec=dict(geometry=row["geometry"],name=row["name"],first=len(prefix),branches=[],paths={})
    if env.status is not Status.RUNNING or truth_kind(env)!="F":return rec
    visited=set()
    for mode in ("exit","repair"):
        e=clone(env);acts=prefix.copy();used=set();count=0
        while e.status is Status.RUNNING and truth_kind(e)=="F" and count<4:
            u=e.position;edges=top.edges[u];goal=e.level.goal
            if u not in visited and (len(edges)>=3 or len(edges)==2 and rng.random()<.09):
                visited.add(u);digest="".join(map(str,acts))
                outcomes={str(a):single.branch(clone(e),a,top) for a,q in edges}
                rec["branches"].append(dict(prefix=digest,mode=mode,outcomes=outcomes));count+=1
            target=goal if mode=="exit" else min((s for s,c in top.sites.items() if c=="R"),key=lambda p:top.dist[p][u])
            if u not in used and len(edges)>=3 and rng.random()<.13:
                a=rng.choice(edges)[0];used.add(u)
            else:a=top.move(e,target)
            e.step(MOVES[a]);acts.append(a)
        rec["paths"][mode]="".join(map(str,acts))
    return rec

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("n",type=int);p.add_argument("--offset",type=int,default=4000)
    p.add_argument("--output",default="goal-branches.jsonl");a=p.parse_args()
    bank,_=rows("large");path=HERE/a.output
    done={json.loads(l)["geometry"] for l in path.read_bytes().splitlines()} if path.exists() else set()
    with path.open("a",encoding="utf8") as out:
        for row in bank[a.offset:a.offset+a.n]:
            if row["geometry"] in done:continue
            r=record(row);out.write(json.dumps(r,separators=(",",":"))+"\n");out.flush();done.add(row["geometry"])
            if len(done)%100==0:print("goal training maps",len(done),flush=True)
