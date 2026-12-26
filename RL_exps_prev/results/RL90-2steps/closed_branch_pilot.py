"""Check actual W9 entrances into fully seen, irrelevant branches and their resource opportunity."""
import argparse
from collections import Counter,deque
import ctypes as ct
from functools import lru_cache
import json
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,ROOT,SURVEY,encode,put,digest


@lru_cache(1)
def dll():
    d=ct.CDLL(str(SURVEY/"closed_branch.dll"))
    d.closed_branches.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
    return d


@lru_cache(1024)
def masks(raw,w,h,goal):
    out=ct.create_string_buffer(w*h)
    assert dll().closed_branches(raw,w,h,goal,out)==1
    return out.raw


@lru_cache(1)
def source():
    return (ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()


def known_neighbors(mem,w,p):
    for dx,dy in ((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)):
        q=p+dx+w*dy
        if mem[q] not in b"#?" and (not(dx and dy) or mem[p+dx] not in b"#?" and mem[p+w*dy] not in b"#?"):
            yield q
        else:yield p


def component(start,cut,neighbors):
    seen={start};queue=deque(seen)
    while queue:
        p=queue.popleft()
        for q in neighbors(p):
            if q!=cut and q not in seen:seen.add(q);queue.append(q)
    return seen


def inspect(b,raw,p):
    if p in (*b.points["F"],*b.points["R"],b.goal):return 0,{}
    mem=bytearray(raw);mem[b.goal]=ord("B");w=b.width
    following=lambda q:known_neighbors(mem,w,q)
    groups={};cache={};has_open=False;mask=0
    for a,q in enumerate(following(p)):
        if q==p:continue
        if q not in cache:
            group=component(q,p,following)
            active=any(z==b.goal or mem[z] in b"FR" or any(raw[j]==63 for j in b.around[z]) for z in group)
            for z in group:cache[z]=(group,active)
        group,active=cache[q]
        if active:has_open=True
        else:mask|=1<<a;groups[a]=group
    return (mask,groups) if has_open else (0,{})


def run(i):
    folder=SURVEY/"closed-branch-pilot";folder.mkdir(exist_ok=True);path=folder/f"{i:05}.json"
    if path.exists():return
    row=json.loads(source()[i]);base=json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())
    assert row["geometry"]==base["geometry"];b=Board(row);trip=Trip(b)
    acts=bytes.fromhex(base["base"]["actions"]);limit=base["first_irreversible"];entries=[]
    positions=[b.start]
    for a in acts:positions.append(b.table[positions[-1]][a])
    cache={};sampled=0;checks=0
    for t,a in enumerate(acts):
        trip.snapshot();p=trip.p;assert positions[t]==p;raw=bytes(trip.memory)
        fast=masks(raw,b.width,b.height,b.goal)[p]
        inside=bool(fast&(1<<a))
        if inside or sampled<4 and (t%11==0 or t==limit):
            key=(raw,p)
            if key not in cache:cache[key]=inspect(b,raw,p);checks+=1
            slow,groups=cache[key];assert fast==slow,(i,t,p,fast,slow)
            if not inside:sampled+=1
            else:
                group=groups[a];q=positions[t+1]
                assert group==component(q,p,lambda z:b.table[z])
                d={p:0};queue=deque(d)
                while queue:
                    u=queue.popleft()
                    for z in b.table[u]:
                        if z in group and z not in d:d[z]=d[u]+1;queue.append(z)
                for z in group:
                    assert all(b.lengths[k][z]==b.lengths[k][p]+d[z] for k in ("F","R"))
                exit_pos=next((j for j in range(t+1,len(positions)) if positions[j] not in group),None)
                if exit_pos is not None:assert positions[exit_pos]==p
                entries.append(dict(t=t,p=p,a=a,size=len(group),returned=exit_pos,alive_before=limit is None or t<=limit,
                                    fuel=trip.f,health=trip.h,mask=fast,inside_cells_checked=len(group)))
        trip.step(a)
    assert trip.status==base["base"]["outcome"]
    put(path,encode(dict(index=i,geometry=row["geometry"],success=trip.status=="SUCCESS",actions=len(acts),
                         last_viable=limit,entries=entries,independent_checks=checks)))


def summarize():
    files=[];stats=Counter();cases=[]
    for i in range(600):
        p=SURVEY/"closed-branch-pilot"/f"{i:05}.json";files.append(p);r=json.loads(p.read_bytes());entries=r["entries"]
        live=[e for e in entries if e["alive_before"]]
        stats.update(maps=1,baseline_wins=int(r["success"]),actions=r["actions"],entrances=len(entries),
                     maps_with_entry=int(bool(entries)),live_entrances=len(live),live_maps=int(bool(live)),
                     failed_live=int(not r["success"] and bool(live)),successful_live=int(r["success"] and bool(live)),
                     returned=sum(e["returned"] is not None for e in entries),depleted_inside=sum(e["returned"] is None for e in entries),
                     slow_graphs=r["independent_checks"],component_gauge_checks=sum(e["inside_cells_checked"]*2 for e in entries))
        if live and not r["success"]:cases.append(i)
    from pack_selection_runs import archive
    archive("closed-branch-training",files)
    out=dict(stats=stats,failed_live_indices=cases,proceed=len(cases)>=6,plan=digest(HERE/"closed-branch-plan.json"),
             archive=digest(HERE/"closed-branch-training.zip"),kernel=digest(SURVEY/"closed_branch.dll"))
    put(SURVEY/"closed-branch-audit.json",encode(out));print(stats,cases,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=2);args=parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(run,range(600),chunksize=5)):
            if j%200==199:print(j+1,flush=True)
    summarize()
