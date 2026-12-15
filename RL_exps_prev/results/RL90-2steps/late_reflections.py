"""Inspect late W9 orientation sensitivity on actual trips, with three reflected physical simulators."""
from collections import Counter
import json
import sys
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def sample():
    good={};bad=[]
    for i,line in enumerate(source()[:1600]):
        r=json.loads(line);p=SURVEY/"terminal-credit-data"/f"{i:05}.json"
        cases=json.loads(p.read_bytes())["cases"]
        case=next(v for k,v in cases.items() if "1" not in k)
        if case["tail"] is None:continue
        if case["ordinary"]=="SUCCESS":good.setdefault(r["tier"],[]).append(i)
        elif case["tail"]["outcome"]=="SUCCESS":bad.append((i,r["tier"]))
    assert len(bad)==51
    selected={}
    for i,tier in bad:
        selected[i]="failure"
        nearest=sorted(good[tier],key=lambda j:(abs(i-j),j))[:2]
        assert len(nearest)==2
        for j in nearest:good[tier].remove(j);selected[j]="success"
    path=HERE/"late-reflection-sample.json";put(path,encode(selected))
    return selected


def measure(job):
    i,label=job;out=SURVEY/"late-reflection-data";out.mkdir(exist_ok=True)
    dest=out/f"{i:05}.json"
    if dest.exists():return
    sys.path.insert(0,str(SURVEY))
    from clone_wave4 import env_for,MOVES
    from orientation_policy import grid,turn,permutations
    from global_atlas import parent
    from composed import late_scores
    from audit_fuel_gradient import Board,Trip
    row=json.loads(source()[i])
    tree=json.loads((SURVEY/"sequential-return-data"/dest.name).read_bytes())
    k=next(k for k in tree["leaves"] if "1" not in k);leaf=tree["leaves"][k];seq=bytes.fromhex(leaf["actions"])
    case=json.loads((SURVEY/"terminal-credit-data"/dest.name).read_bytes())["cases"][k]
    start=case["prefix"];length=len(seq)-start;assert length>0
    ticks={start+(length-1)*j//7 for j in range(8)}
    env=env_for(row);pair=(None,None)
    twins={t:env_for({**row,"grid":grid(tuple(row["grid"]),t)}) for t in (2,4,6)}
    replay=Trip(Board(row));rows=[]
    for step,a in enumerate(seq):
        v=env.view
        if step in ticks:
            assert int(parent().adjust(v,pair).argmax())==a,(i,step)
            active=late_scores(v,pair,1) is not None
            mapped=[]
            for t,other in twins.items():
                actual=other.view;assert turn(v,t)==actual,(i,step,t)
                transformed=int(parent().adjust(actual,pair).argmax()) if active else permutations[t][a]
                mapped.append(permutations[t].index(transformed))
            rows.append(dict(step=step,late=active,w9=a,alternate=mapped))
        pair=(v.fuel_distance,v.repair_distance)
        env.step(MOVES[a]);replay.step(a)
        for t,other in twins.items():other.step(MOVES[permutations[t][a]])
    assert all(e.status.name==leaf["outcome"] for e in (env,*twins.values()))
    assert replay.status==leaf["outcome"] and replay.n==env.steps
    put(dest,encode(dict(index=i,label=label,geometry=row["geometry"],tier=row["tier"],outcome=replay.status,
                         steps=replay.n,first_both=start,measured=rows)))


def result(selected):
    from pack_selection_runs import archive
    directory=SURVEY/"late-reflection-data";files=[];stats={}
    for i,label in selected.items():
        p=directory/f"{i:05}.json";r=json.loads(p.read_bytes());files.append(p)
        assert r["index"]==i and r["label"]==label
        c=stats.setdefault(label,Counter());c.update(maps=1,independent_steps=r["steps"],reflected_steps=3*r["steps"])
        changed=False
        for row in r["measured"]:
            c["states"]+=1;c["late"]+=row["late"]
            count=sum(a!=row["w9"] for a in row["alternate"]);changed|=bool(count)
            c["states_changed"]+=bool(count)
            for j,a in enumerate(row["alternate"]):c[f"changed_{j}"]+=int(a!=row["w9"])
        c["maps_changed"]+=changed
    archive("late-reflection-pilot",files)
    report=dict(counts=stats,proceed=stats["failure"]["maps_changed"]>=6,
                sample=digest(HERE/"late-reflection-sample.json"),archive=digest(HERE/"late-reflection-pilot.zip"))
    put(SURVEY/"late-reflection-pilot.json",encode(report));print(report,flush=True)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    selected=sample()
    with ProcessPoolExecutor(1) as pool:
        for j,_ in enumerate(pool.map(measure,selected.items())):
            if j%25==24:print(j+1,flush=True)
    result(selected)
