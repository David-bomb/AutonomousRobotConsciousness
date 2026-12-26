"""Replay W9, unrestricted composition, and the early expanded proposal on 100 unused training rows."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from audit_fuel_gradient import Board,Trip
from closed_branch_pilot import source
from composition_entry import combine,proposals,verify_sources
from composition_trials import environment,MEMBERS
from pack_selection_runs import archive
from prepare_wave3 import HERE,SURVEY,digest,encode,put

MODES=("w9","composition","early_expanded")


def run(index):
    row=json.loads(source()[index]);folder=SURVEY/"combined-ablation-runs";folder.mkdir(exist_ok=True)
    path=folder/f"{index:05}.json"
    if path.exists():return
    env_for,moves,status,clone=environment()
    from combined_action import candidate
    stack=[(env_for(row),(None,None),bytearray(),MODES)];records={}
    while stack:
        env,pair,seq,modes=stack.pop()
        while env.status==status.RUNNING:
            v=env.view;need=MEMBERS if "composition" in modes else ()
            actions=proposals(v,pair,need);original=actions["w9"]
            if "composition" in modes:
                actions["composition"]=combine(original,[actions[n] for n in MEMBERS])
            if "early_expanded" in modes:
                other=candidate(v,pair);actions["early_expanded"]=other[0] if other else original
                assert other is None or other[1]==original
            groups={}
            for k in modes:groups.setdefault(actions[k],[]).append(k)
            items=list(groups.items());pair=v.fuel_distance,v.repair_distance
            for act,ids in items[1:]:
                child=clone(env);child.step(moves[act]);stack.append((child,pair,seq+bytes([act]),ids))
            act,modes=items[0];seq.append(act);env.step(moves[act])
        for k in modes:
            records[k]=dict(actions=seq.hex(),steps=env.steps,outcome=env.status.name,refuels=env.refuels,repairs=env.repairs)
    board=Board(row);checked=0;verified={}
    for k,r in records.items():
        if r["actions"] not in verified:
            t=Trip(board)
            for act in bytes.fromhex(r["actions"]):t.step(act)
            verified[r["actions"]]=t.verdict();checked+=t.n
        assert all(verified[r["actions"]][field]==r[field] for field in ("steps","outcome","refuels","repairs"))
    put(path,encode(dict(index=index,geometry=row["geometry"],verified_steps=checked,runs=records)))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);args=p.parse_args()
    sources=verify_sources()
    with ProcessPoolExecutor(args.workers) as pool:list(pool.map(run,range(1600,1700)))
    paths=sorted((SURVEY/"combined-ablation-runs").glob("*.json"));assert len(paths)==100
    counts={m:Counter() for m in MODES};steps=0
    for path in paths:
        r=json.loads(path.read_bytes());base=r["runs"]["w9"]["outcome"]=="SUCCESS";steps+=r["verified_steps"]
        for mode,tr in r["runs"].items():
            won=tr["outcome"]=="SUCCESS";counts[mode].update(success=int(won),rescued=int(won and not base),lost=int(base and not won))
    archive("combined-credit-ablation",paths)
    put(SURVEY/"combined-credit-ablation.json",encode(dict(counts=counts,independent_steps=steps,source_seals=sources,
        data_indices=[1600,1699],plan=digest(HERE/"combined-credit-plan.json"),archive=digest(HERE/"combined-credit-ablation.zip"))))
    print(counts,flush=True)
