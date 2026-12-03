"""Measure necessary physical detours, then test the registered choices on real terminal trips."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import sys
from audit_fuel_gradient import Board,Trip,goal_dist
from closed_branch_pilot import source,component
from prepare_wave3 import HERE,SURVEY,digest,encode,put


@lru_cache(1)
def dll():
    d=ct.CDLL(str(SURVEY/"resource_pockets.dll"))
    d.resource_pockets.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
    return d


@lru_cache(1024)
def masks(raw,w,h,goal):
    out=ct.create_string_buffer(w*h);assert dll().resource_pockets(raw,w,h,goal,out)==1
    return out.raw


def scan(i):
    folder=SURVEY/"resource-pocket-scan";folder.mkdir(exist_ok=True);path=folder/f"{i:05}.json"
    if path.exists():return
    row=json.loads(source()[i]);r=json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())
    assert row["geometry"]==r["geometry"];b=Board(row);trip=Trip(b);w,h=b.width,b.height
    goal=goal_dist(b);landmarks={*b.points["F"],*b.points["R"],b.goal}
    known=masks(b.tiles.encode(),w,h,b.goal);records=[];checked=set()
    for t,a in enumerate(bytes.fromhex(r["base"]["actions"])):
        trip.snapshot();p=trip.p;q=b.table[p][a];legal=sum(1<<j for j,z in enumerate(b.table[p]) if z!=p)
        forced=masks(bytes(trip.memory),w,h,b.goal)[p]&legal
        assert forced & ~known[p]==0,(i,t,p,forced,known[p])
        if known[p]&(1<<a):
            if (p,a) not in checked:
                subtree=component(q,p,lambda z:b.table[z])
                assert not subtree&landmarks and q!=p and p not in landmarks
                assert all(field[q]==field[p]+1 for field in (goal,b.lengths["F"],b.lengths["R"]))
                checked.add((p,a))
            alive=r["first_irreversible"] is None or t<=r["first_irreversible"]
            records.append([t,p,a,int(bool(forced&(1<<a))),int(alive),min(trip.f-b.lengths["F"][p],2*trip.h-b.lengths["R"][p])])
        trip.step(a)
    assert trip.status==r["base"]["outcome"]
    put(path,encode(dict(index=i,geometry=r["geometry"],success=trip.status=="SUCCESS",actions=trip.n,checks=len(checked),entries=records)))


def trips(i):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(SURVEY))
    from clone_wave4 import env_for,MOVES,Status
    from grouped_search import clone
    from global_atlas import parent
    from maze.grid import destination
    folder=SURVEY/"resource-pocket-trips";folder.mkdir(exist_ok=True);path=folder/f"{i:05}.json"
    if path.exists():return
    row=json.loads(source()[i]);b=Board(row);w,h=b.width,b.height;full=masks(b.tiles.encode(),w,h,b.goal)
    old=json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]
    scanrow=json.loads((SURVEY/"resource-pocket-scan"/f"{i:05}.json").read_bytes())
    base=bytes.fromhex(old["actions"])
    arms={};moves={};common=Trip(b)
    for act in base:common.step(act)
    baseline=dict(actions=base.hex(),outcome=common.status,steps=common.n,repair=common.services["R"],fuel=common.services["F"])
    events=scanrow["entries"];active=[]
    for k in range(5):
        any_edit=any(k==2 or k==1 and e[3] or k==3 and e[5]<=3 or k==4 and e[5]<=8 for e in events)
        if any_edit:active.append(k)
        else:arms[k]=baseline;moves[k]=0
    stack=[(env_for(row),(None,None),bytearray(),active,{k:0 for k in active})] if active else []
    while stack:
        env,pair,log,active,n=stack.pop()
        while env.status==Status.RUNNING:
            v=env.view;x,y=v.position;p=y*w+x;slack=min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)
            q=parent().adjust(v,pair);own=int(q.argmax());branches={}
            pub=None;legal=None
            for k in active:
                mask=full[p]
                if k==1:
                    if pub is None:pub=masks("".join(v.memory).encode(),w,h,b.goal)[p]
                    mask=pub
                a=own
                if mask&(1<<a) and (k in (1,2) or slack<=(3 if k==3 else 8)):
                    if legal is None:legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
                    allowed=legal & np.array([not(mask&(1<<j)) for j in range(8)])
                    if allowed.any():a=int(np.where(allowed,q,-np.inf).argmax())
                n[k]+=int(a!=own);branches.setdefault(a,[]).append(k)
            pair=v.fuel_distance,v.repair_distance
            paths=list(branches.items())
            for a,ks in paths[1:]:
                child=clone(env);child.step(MOVES[a]);other=log.copy();other.append(a)
                stack.append((child,pair,other,ks,{k:n[k] for k in ks}))
            a,active=paths[0];env.step(MOVES[a]);log.append(a)
        for k in active:
            arms[k]=dict(actions=log.hex(),outcome=env.status.name,steps=env.steps,repair=env.repairs,fuel=env.refuels);moves[k]=n[k]
    put(path,encode(dict(index=i,geometry=row["geometry"],arms=arms,interventions=moves)))


def summarize(phase):
    folder=SURVEY/("resource-pocket-"+phase);files=[];stats=Counter();methods=[Counter() for _ in range(5)]
    for i in range(600):
        p=folder/f"{i:05}.json";files.append(p);r=json.loads(p.read_bytes())
        if phase=="scan":
            es=r["entries"];live=[e for e in es if e[4]]
            stats.update(maps=1,actions=r["actions"],checks=r["checks"],entries=len(es),public=sum(e[3] for e in es),
                         map_entries=int(bool(es)),failed_live=int(not r["success"] and bool(live)),
                         failed_public_live=int(not r["success"] and any(e[3] for e in live)),
                         won_live=int(r["success"] and bool(live)))
        else:
            row=json.loads(source()[i]);b=Board(row);unique={};base=r["arms"]["0"]["outcome"]=="SUCCESS"
            for tag,log in r["arms"].items():
                key=log["actions"]
                if key not in unique:
                    t=Trip(b)
                    for a in bytes.fromhex(key):t.step(a)
                    unique[key]=t;stats["actions"]+=t.n
                t=unique[key];assert (t.status,t.n,t.services["F"],t.services["R"])==(log["outcome"],log["steps"],log["fuel"],log["repair"])
                wins=t.status=="SUCCESS"
                methods[int(tag)].update(wins=int(wins),gain=int(wins and not base),loss=int(base and not wins),edits=r["interventions"][tag])
    from pack_selection_runs import archive
    archive("resource-pocket-"+phase,files)
    ok=stats["failed_live"]>=6 if phase=="scan" else any(x["gain"]-x["loss"]>=4 for x in methods[3:])
    result=dict(stats=stats,methods=methods,proceed=ok,plan=digest(HERE/"resource-pocket-plan.json"),
                archive=digest(HERE/("resource-pocket-"+phase+".zip")))
    put(SURVEY/("resource-pocket-"+phase+".json"),encode(result));print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("scan","trips"));p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if args.phase=="trips":assert json.loads((SURVEY/"resource-pocket-scan.json").read_bytes())["proceed"]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(scan if args.phase=="scan" else trips,range(600),chunksize=4)):
            if j%200==199:print(j+1,flush=True)
    summarize(args.phase)
