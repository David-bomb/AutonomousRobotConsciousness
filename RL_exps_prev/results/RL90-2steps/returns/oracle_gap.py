"""Train-only discrepancy between shortest full-map continuation and actual rollout."""
import argparse
from collections import Counter,deque
from copy import copy
import heapq
from hashlib import sha256
import json
from pathlib import Path
import sys

from audit import HERE,ROOT,Environment,Level,MOVES,Status,destination

def field(grid,point):
    queue=deque([point])
    found={point:0}
    while queue:
        p=queue.popleft()
        for m in MOVES:
            q=destination(grid,p,m)
            if q is not None and q not in found:
                found[q]=found[p]+1
                queue.append(q)
    return found

class Teacher:
    def __init__(self,env):
        self.sites=list(env._services)+[env.level.goal]
        self.kind=[env._services.get(p,"B") for p in self.sites]
        self.dist=[field(env.level.grid,p) for p in self.sites]
        self.cache={}
    def optimum(self,env):
        if env.status!=Status.RUNNING:
            return 0 if env.status==Status.SUCCESS else None
        key=env.position,env.fuel,env.health,env.steps%2,env.limit-env.steps
        if key in self.cache:
            return self.cache[key]
        queue=[(0,env.position,env.fuel,env.health)]
        best={}
        while queue:
            t,pos,f,h=heapq.heappop(queue)
            if pos==self.sites[-1]:
                self.cache[key]=t
                return t
            phase=(env.steps+t)%2
            frontier=best.setdefault((pos,phase),[])
            if any(f0>=f and h0>=h for f0,h0 in frontier):
                continue
            frontier.append((f,h))
            for p,k,distance in zip(self.sites,self.kind,self.dist):
                d=distance.get(pos)
                if not d or d>min(f,2*h-phase,env.limit-env.steps-t):
                    continue
                nf=f-d
                nh=h-(phase+d)//2
                if k=="F":
                    nf=100
                if k=="R":
                    nh=100
                if k=="B" or min(nf,nh)>0:
                    heapq.heappush(queue,(t+d,p,nf,nh))
        self.cache[key]=None
        return None

def cell_oracle(env,teacher):
    if env.status!=Status.RUNNING:
        return 0 if env.status==Status.SUCCESS else None
    grid=env.level.grid
    goal=env.level.goal
    nodes=[(teacher.dist[-1][env.position],0,env.position,env.fuel,env.health)]
    fronts={}
    while nodes:
        _,t,p,f,h=heapq.heappop(nodes)
        if p==goal:
            return t
        phase=(env.steps+t)%2
        if (f<min(teacher.dist[0][p],teacher.dist[1][p],teacher.dist[-1][p]) or
            2*h-phase<min(teacher.dist[2][p],teacher.dist[3][p],teacher.dist[-1][p])):
            continue
        front=fronts.setdefault((p,phase),[])
        if any(f0>=f and h0>=h and t0<=t for f0,h0,t0 in front):
            continue
        front.append((f,h,t))
        if env.steps+t>=env.limit:
            continue
        for m in MOVES:
            q=destination(grid,p,m)
            if q is None:
                continue
            k=grid[q[1]][q[0]]
            nf=100 if k=="F" else f-1
            nh=100 if k=="R" else h-phase
            if q==goal or min(nf,nh)>0:
                heapq.heappush(nodes,(t+1+teacher.dist[-1][q],t+1,q,nf,nh))
    return None

def run(raw,check):
    maps={r["geometry"]:r for s in (ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines() if (r:=json.loads(s))}
    counts=Counter()
    cases=[]
    output=raw.with_suffix(".oracle.jsonl")
    with output.open("w",encoding="utf8") as stream:
        for line in raw.read_bytes().splitlines():
            rec=json.loads(line)
            row=maps[rec["geometry"]]
            points={p["step"]:p for p in rec["branches"]}
            if not points:
                continue
            env=Environment(Level.parse("\n".join((row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]))))
            teacher=Teacher(env)
            for step,a in enumerate(rec["baseline"]["actions"]):
                if step in points:
                    point=points[step]
                    lengths={}
                    wins={}
                    for idx,outcome in point["outcomes"].items():
                        branch=copy(env)
                        branch._memory=copy(env._memory)
                        branch.step(MOVES[int(idx)])
                        d=teacher.optimum(branch)
                        if check and counts["cell_checks"]<80 and counts["actions"]%37==0:
                            assert cell_oracle(branch,teacher)==d,(row["name"],step,idx,d)
                            counts["cell_checks"]+=1
                        lengths[idx]=None if d is None else 1+d
                        wins[idx]=outcome[0]=="SUCCESS"
                        assert not wins[idx] or (d is not None and d+1<=len(outcome[2]))
                        counts["actions"]+=1
                        counts["feasible_under_teacher"]+=d is not None
                        counts["feasible_but_rollout_failed"]+=d is not None and not wins[idx]
                    viable=[d for d in lengths.values() if d is not None]
                    shortest=min(viable,default=None)
                    best=[a_ for a_,d in lengths.items() if d is not None and d==shortest]
                    counts["prefixes"]+=1
                    counts["no_feasible_action"]+=not viable
                    gap=bool(any(wins.values()) and not any(wins[j] for j in best))
                    if gap and check:
                        for action,expected in lengths.items():
                            branch=copy(env)
                            branch._memory=copy(env._memory)
                            branch.step(MOVES[int(action)])
                            gd=cell_oracle(branch,teacher)
                            assert (None if gd is None else gd+1)==expected,(row["name"],step,action,gd,expected)
                            counts["gap_cell_checks"]+=1
                    counts["all_shortest_fail_but_longer_wins"]+=gap
                    counts["incumbent_shortest_fails_longer_wins"]+=(
                        a in best and not wins[a] and any(wins[j] and lengths[j]>shortest for j in wins if lengths[j] is not None))
                    result=dict(name=row["name"],step=step,position=env.position,fuel=env.fuel,health=env.health,
                                own=a,lengths=lengths,actual=wins,all_shortest_fail_but_longer_wins=gap)
                    stream.write(json.dumps(result,separators=(",",":"))+"\n")
                    if gap and len(cases)<8:
                        cases.append(result)
                if step>=max(points):
                    break
                env.step(MOVES[int(a)])
    report=dict(source_sha256=sha256(raw.read_bytes()).hexdigest(),counts=dict(counts),examples=cases,
                output_sha256=sha256(output.read_bytes()).hexdigest())
    raw.with_suffix(".oracle-summary.json").write_text(json.dumps(report,indent=2))
    print(dict(counts),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    run(HERE/args.source,args.check)
