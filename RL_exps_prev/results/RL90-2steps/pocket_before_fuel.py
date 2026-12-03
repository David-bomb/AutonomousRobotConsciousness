"""Measure pocket avoidance confined to the period in which the initial fuel is still in use."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np
from closed_branch_pilot import source
from audit_fuel_gradient import Board,Trip
from resource_pocket_trials import masks
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from global_atlas import parent
from grouped_search import clone
from first_refuel import no_prior_fuel
from maze.grid import destination

OPTIONS=[("base",0,False)]+[(kind,cut,once) for kind in ("public","true") for cut in (3,8) for once in (False,True)]


def collect(i):
    import torch
    torch.set_num_threads(1)
    name=f"{i:05}.json";path=SURVEY/"pocket-before-fuel"/name
    path.parent.mkdir(exist_ok=True)
    if path.exists():return
    row=json.loads(source()[i]);b=Board(row);w,h=b.width,b.height
    full=masks(b.tiles.encode(),w,h,b.goal)
    before=json.loads((SURVEY/"late-opportunity-data"/name).read_bytes())
    assert before["geometry"]==row["geometry"]
    base=bytes.fromhex(before["base"]["actions"]);t=Trip(b);eligible={k:False for k in range(1,9)}
    for a in base:
        t.snapshot();p=t.p
        if full[p]&(1<<a) and t.f-b.lengths["F"][p]<=8 and not t.services["F"]:
            pub=masks(bytes(t.memory),w,h,b.goal)[p]
            for k,(kind,cut,_) in enumerate(OPTIONS[1:],1):
                if t.f-b.lengths["F"][p]<=cut and (kind=="true" or pub&(1<<a)):eligible[k]=True
        t.step(a)
    baseout=dict(actions=base.hex(),outcome=t.status,steps=t.n,fuel=t.services["F"],repair=t.services["R"])
    assert t.status==before["base"]["outcome"]
    answers={k:baseout for k in range(9) if not eligible.get(k,False)}
    changes={k:[] for k in answers};active=[k for k,z in eligible.items() if z]
    stack=[(env_for(row),(None,None),bytearray(),active,{k:[] for k in active})] if active else []
    while stack:
        env,pair,moves,ids,events=stack.pop()
        while env.status==Status.RUNNING:
            v=env.view;q=parent().adjust(v,pair);own=int(q.argmax());p=v.position[1]*w+v.position[0]
            pub=None;legal=None;choices={}
            for k in ids:
                kind,cut,once=OPTIONS[k];a=own
                if not env.refuels and not (once and events[k]) and v.fuel-v.fuel_distance<=cut and full[p]&(1<<own):
                    mask=full[p]
                    if kind=="public":
                        if pub is None:pub=masks("".join(v.memory).encode(),w,h,b.goal)[p]
                        mask=pub
                    if mask&(1<<own):
                        if legal is None:legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
                        allowed=legal & np.array([not(mask&(1<<j)) for j in range(8)])
                        if allowed.any():a=int(np.where(allowed,q,-np.inf).argmax())
                if a!=own:
                    events[k].append([env.steps,own,a,int(no_prior_fuel(v.memory,v.position,v.fuel))])
                choices.setdefault(a,[]).append(k)
            pair=(v.fuel_distance,v.repair_distance)
            branches=list(choices.items())
            for a,ks in branches[1:]:
                child=clone(env);child.step(MOVES[a]);log=moves.copy();log.append(a)
                stack.append((child,pair,log,ks,{k:events[k] for k in ks}))
            a,ids=branches[0];env.step(MOVES[a]);moves.append(a)
        for k in ids:
            answers[k]=dict(actions=moves.hex(),outcome=env.status.name,steps=env.steps,fuel=env.refuels,repair=env.repairs)
            changes[k]=events[k]
    put(path,encode(dict(index=i,geometry=row["geometry"],arms=answers,changes=changes)))


def summarize():
    files=[];groups=[[Counter(),Counter()] for _ in OPTIONS];steps=0
    for i in range(600):
        path=SURVEY/"pocket-before-fuel"/f"{i:05}.json";files.append(path);r=json.loads(path.read_bytes())
        b=Board(json.loads(source()[i]));base=r["arms"]["0"]["outcome"]=="SUCCESS";replayed={}
        for key,arm in r["arms"].items():
            actions=arm["actions"];events=r["changes"][key];k=int(key)
            if actions not in replayed:
                t=Trip(b);first=None
                for j,a in enumerate(bytes.fromhex(actions)):
                    t.step(a)
                    if first is None and t.services["F"]:first=j+1
                replayed[actions]=(t,first);steps+=t.n
            t,first=replayed[actions]
            assert (t.status,t.n,t.services["F"],t.services["R"])==(arm["outcome"],arm["steps"],arm["fuel"],arm["repair"])
            assert all(first is None or j<first for j,_,_,_ in events)
            assert not OPTIONS[k][2] or len(events)<=1
            won=t.status=="SUCCESS";g=groups[k][i//300]
            g.update(wins=int(won),gain=int(won and not base),loss=int(base and not won),edits=len(events),
                     first_fuel=int(bool(t.services["F"])),public_unknown=sum(not z[-1] for z in events))
            if base and not won:g["lost_"+t.status]+=1
    eligible=[]
    for k,halves in enumerate(groups):
        if OPTIONS[k][0]!="true":continue
        d=[z["gain"]-z["loss"] for z in halves]
        if min(d)>0 and sum(d)>=4:eligible.append(k)
    from pack_selection_runs import archive
    archive("pocket-before-fuel",files)
    out=dict(options=OPTIONS,results=groups,qualified=eligible,replayed_actions=steps,
             plan=digest(HERE/"pocket-before-fuel-plan.json"),archive=digest(HERE/"pocket-before-fuel.zip"))
    put(SURVEY/"pocket-before-fuel.json",encode(out))
    print([(OPTIONS[k],[(z["wins"], z["gain"],z["loss"]) for z in two]) for k,two in enumerate(groups)],eligible,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(collect,range(600),chunksize=4)):
            if i%200==199:print(i+1,flush=True)
    summarize()
