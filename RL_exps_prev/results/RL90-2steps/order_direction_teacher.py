"""Replay counterfactuals that know the next service direction only under a public order certificate."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from first_refuel import no_prior_fuel
from global_atlas import parent
from grouped_search import clone
from necessary_order import certificate

OPTIONS=[(0,0)]+[(types,cut) for types in (1,2,3) for cut in (1,3,8)]


def collect(i):
    import torch
    torch.set_num_threads(1)
    folder=SURVEY/"order-direction-teacher";folder.mkdir(exist_ok=True);path=folder/f"{i:05}.json"
    if path.exists():return
    row=json.loads(source()[i]);b=Board(row)
    reference=json.loads((SURVEY/"late-opportunity-data"/path.name).read_bytes())
    screen=json.loads((SURVEY/"service-order-screen"/path.name).read_bytes())
    assert row["geometry"]==screen["geometry"]==reference["geometry"]
    original=bytes.fromhex(reference["base"]["actions"]);t=Trip(b);active=set()
    for state,own in zip(screen["states"],original):
        assert t.n==state["step"] and state["selected"]==own
        kind=state["union"]
        field=b.lengths["F" if kind==1 else "R"]
        if kind in (1,2) and field[b.table[t.p][own]]>=field[t.p]:
            if any(state["public"][j]&kind and field[q]<field[t.p] for j,q in enumerate(b.table[t.p])):
                active.update(k for k,(types,cut) in enumerate(OPTIONS)
                              if types&kind and 0<=state["slack"]<=cut)
        t.step(own)
    common=dict(actions=original.hex(),outcome=reference["base"]["outcome"],edits=[])
    runs={k:common for k in range(len(OPTIONS)) if k not in active}
    stack=[(env_for(row),(None,None),bytearray(),sorted(active),{k:[] for k in active})] if active else []
    while stack:
        env,pair,seq,ids,events=stack.pop()
        while env.status==Status.RUNNING:
            v=env.view;p=v.position[0]+v.position[1]*b.width;q=parent().adjust(v,pair);own=int(q.argmax())
            slack=v.fuel-v.fuel_distance;kind=0;best=own
            if not env.refuels and 0<=slack<=8 and no_prior_fuel(v.memory,v.position,v.fuel):
                kind,masks=certificate(v,pair)
                if kind in (1,2):
                    field=b.lengths["F" if kind==1 else "R"]
                    valid=((masks&kind)!=0) & [field[n]==field[p]-1 for n in b.table[p]]
                    if valid.any() and field[b.table[p][own]]>=field[p]:
                        best=int(np.where(valid,q,-np.inf).argmax())
            choices={}
            for k in ids:
                types,cut=OPTIONS[k]
                a=best if types&kind and 0<=slack<=cut else own
                if a!=own:events[k].append([env.steps,kind,own,a])
                choices.setdefault(a,[]).append(k)
            pair=(v.fuel_distance,v.repair_distance);branches=list(choices.items())
            for a,ks in branches[1:]:
                child=clone(env);child.step(MOVES[a]);log=seq.copy();log.append(a)
                stack.append((child,pair,log,ks,{k:events[k] for k in ks}))
            a,ids=branches[0];seq.append(a);env.step(MOVES[a])
        for k in ids:runs[k]=dict(actions=seq.hex(),outcome=env.status.name,edits=events[k])
    put(path,encode(dict(geometry=row["geometry"],runs=runs)))


def summarize():
    files=sorted((SURVEY/"order-direction-teacher").glob("*.json"));assert len(files)==600
    totals=[Counter() for _ in OPTIONS];steps=0
    for i,file in enumerate(files):
        row=json.loads(source()[i]);b=Board(row);r=json.loads(file.read_bytes());assert r["geometry"]==row["geometry"]
        base=r["runs"]["0"]["outcome"]=="SUCCESS";seen={}
        for key,arm in r["runs"].items():
            x=arm["actions"]
            if x not in seen:
                t=Trip(b)
                for a in bytes.fromhex(x):t.step(a)
                seen[x]=t;steps+=t.n
            t=seen[x];assert t.status==arm["outcome"]
            assert all(e[0]<t.first.get("F",t.n+1) for e in arm["edits"])
            win=t.status=="SUCCESS";k=int(key);g=totals[k]
            g.update(wins=int(win),rescues=int(win and not base),losses=int(base and not win),edits=len(arm["edits"]))
            g["net_first300" if i<300 else "net_second300"]+=int(win)-int(base)
    from pack_selection_runs import archive
    archive("order-direction-teacher",files)
    out=dict(options=OPTIONS,counts=totals,independent_actions=steps,plan=digest(HERE/"necessary-order-plan.json"),
             archive=digest(HERE/"order-direction-teacher.zip"))
    put(SURVEY/"order-direction-teacher.json",encode(out))
    print([(opt,g["wins"],g["rescues"],g["losses"]) for opt,g in zip(OPTIONS,totals)],steps,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        for j,_ in enumerate(pool.map(collect,range(600),chunksize=3)):
            if j%200==199:print(j+1,flush=True)
    summarize()
