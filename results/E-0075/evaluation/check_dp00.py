"""Recompute exact physical tree masses and first steps from the seven specified 3x2 fixtures."""
from collections import Counter,defaultdict,deque
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
BR=HERE.parent
RUN=BR/"runs"
EDGES=((0,2),(0,10),(2,4),(2,12),(4,14),(10,12),(12,14))
CASES={"ties":([],0,[2,10],[14],4),"bridge-station":([6],0,[13],[4],14),
       "door-origin":([0],1,[10,14],[4],12),"parallel":([1,3],0,[4,14],[10],14),
       "zero-missing":([0],0,[0],[],14),"absent":([],0,[],[],14),"known-chain":([0,2],0,[4],[10,14],14)}
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def trees(case,weighted):
    required,pos,fs,rs,goal=CASES[case]
    rows=[]
    for edges in combinations(range(7),5):
        if not set(required)<=set(edges):
            continue
        adj=defaultdict(list)
        for e in edges:
            a,b=EDGES[e]
            door=(a+b)//2
            for v in (a,b):
                adj[v].append(door)
                adj[door].append(v)
        queue=deque([pos])
        steps={pos:0}
        first={}
        while queue:
            p=queue.popleft()
            for q in adj[p]:
                if q not in steps:
                    steps[q]=1+steps[p]
                    first[q]={1:1,5:2,-1:3,-5:0}[q-p] if p==pos else first[p]
                    queue.append(q)
        if len(steps)!=11:
            continue
        sensors=tuple(min((steps[x] for x in sites),default=None) for sites in (fs,rs))
        weight=math.prod(1+e%3 for e in edges) if weighted else 1
        rows.append((edges,weight,sensors,first[goal]))
    z=sum(r[1] for r in rows)
    return [(e,Q(w,z),s,f) for e,w,s,f in rows]
def main():
    report=read(RUN/"DP00/result.json")
    totals={}
    for r in report["cases"]:
        key=(r["case"],r["weighted"])
        if key not in totals:
            totals[key]=trees(*key)
        reading=tuple(r["reading"])
        valid=[x for x in totals[key] if x[2]==reading]
        if r.get("fallback"):
            assert Q(r["mass"])==sum(x[1] for x in valid)
            continue
        exp={str(e):w for e,w,s,a in valid}
        assert {k:Q(v) for k,v in r["trees"].items()}==exp
        first=Counter()
        for e,w,s,a in valid:
            first[a]+=w
        assert first=={int(k):Q(v) for k,v in r["directions"].items()}
        assert Q(r["exact_mass"])==sum(exp.values())
    assert len(totals)==14 and {r["search"] for r in report["caps"]}=={"path_cap","prefix_cap"}
    sim=read(RUN/"DP00s/result.json")
    population_count=0
    worst=0.
    for r in sim["results"]:
        raw=read(RUN/"DP00s"/(r["case"]+"-"+r["arm"]+".json"))
        assert [x["seed"] for x in raw]==list(range(7500,7628))
        population_count+=len(raw)
        for x in raw:
            weights=[math.exp(t) for t in x["log_weights"] if t is not None]
            assert x["positive"]==len(weights) and abs(x["evidence"]-sum(weights)/8)<1e-10
            if weights:
                assert abs(x["ess"]-sum(weights)**2/sum(v*v for v in weights))<1e-8
        assert abs(sum(r["estimate"])-mean(x["evidence"] for x in raw))<1e-9
        exact=Counter()
        for e,w,s,a in totals[r["case"],False]:
            if s==tuple(r["readings"]):
                exact[a]+=w
        assert all(abs(q-float(exact[i]))<1e-8 for i,q in enumerate(r["exact"]))
        err=max([abs(sum(r["estimate"])-sum(r["exact"]))]+[abs(a-b) for a,b in zip(r["estimate"],r["exact"])])
        assert abs(err-r["error"])<1e-9
        worst=max(worst,err)
    assert worst<.12 and report["max_error"]<=1e-8
    data=dict(cases=len(CASES),records=len(report["cases"]),checks_complete=True,
              stochastic_populations=population_count,stochastic_max_error=worst,
              exact_primary_sha256=sha(RUN/"DP00/result.json"),stochastic_primary_sha256=sha(RUN/"DP00s/result.json"))
    with (HERE/"DP00-audit.json").open("x",encoding="utf-8") as file:
        json.dump(data,file,indent=2)
    print(json.dumps(data))
if __name__=="__main__":
    main()
