"""Repeat the registered W6 search using the newly fitted opening.pt and frozen opponents."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import sys

from refit import DIP, OUT, RL, STUDY, SURVEY, digest, read, save

PARENT_STUDY=Path(os.environ.get("RL_REPRO_W6_STUDY",str(STUDY)))
NEW=OUT/("selection" if PARENT_STUDY==STUDY else "full-selection")
VECTORS={"opening":"opening_model","switch":"physical_switch","paired":"counterfactual_actor","grammar":"grammar_policy"}
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",RL90_GROUPED="1")
sys.path[:0]=[str(PARENT_STUDY),str(PARENT_STUDY/"survey"),str(PARENT_STUDY/"fuelreturn"),str(STUDY)]
import choose_wave6
import compare_wave6
import search
import opening_model
import torch
torch.set_num_threads(1)
opening_model.HERE=OUT/"trained"
search.HERE=choose_wave6.SURVEY=NEW/"survey"
choose_wave6.HERE=compare_wave6.HERE=NEW


def train_stage(pool, family, stage, ids, count):
    version=choose_wave6.FAMILIES[family][0]
    (search.HERE/"action-search"/version/stage).mkdir(parents=True,exist_ok=True)
    bank=DIP/"results/E-0016/data"/("dev.jsonl" if stage=="dev" else "train.jsonl")
    all_rows=list(map(json.loads,bank.read_bytes().splitlines()))
    offset=100 if stage=="pick" else 0
    rows=[all_rows[offset+25*t+j] for j in range(25) for t in range(4)][:count]
    # Use the original grouped search (distinct policies get a fork only when their actions differ).
    list(pool.map(search_job,[(r,ids,stage,family,version) for r in rows],chunksize=1))
    values=import_module(VECTORS[family]).options()
    folder=search.HERE/"action-search"/version/stage
    reference=SURVEY/"action-search"/version/stage
    totals={};mismatches=[];missing=[]
    for i in ids:
        batch=[]
        for r in rows:
            n=f"{r['name']}.{i}.json";a=read(folder/n);batch.append(a)
            if not (reference/n).is_file():missing.append(n)
            elif a!=read(reference/n):mismatches.append(n)
        totals[i]=dict(wins=sum(r["outcome"]=="SUCCESS" for r in batch),
            entered=sum(r["activated"] is not None for r in batch),total=len(batch),
            outcomes=dict(Counter(r["outcome"] for r in batch)),parameters=values[i])
    save(folder/("scores-"+str(count)+"-"+"-".join(map(str,ids))+".json"),totals)
    save(folder/"repeat-comparison.json",dict(episodes=count*len(ids),differences=mismatches,without_reference=missing))
    print(family,stage,{k:r["wins"] for k,r in totals.items()},"differ",len(mismatches),"without archived counterpart",len(missing),flush=True)


def search_job(job):
    return search.drive(job)


def link_input(source, dest):
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        if digest(dest)!=digest(source):raise ValueError(dest)
    else:shutil.copyfile(source,dest)

def choose_for_parent():
    entries={}
    for family,(version,_) in choose_wave6.FAMILIES.items():
        folder=NEW/"survey/action-search"/version/"pick"
        entries[family]={r["geometry"]:(r["outcome"],r["actions"]) for p in folder.glob("*.0.json") for r in [read(p)]}
    reference=entries["opening"]
    if len(reference)!=100 or any(e!=reference for e in entries.values()):
        raise ValueError("The four selection baselines disagree on the 100 training starts")
    wins=sum(outcome=="SUCCESS" for outcome,_ in reference.values())
    save(NEW/"paired-baseline.json",dict(wins=wins,maps=len(reference),plan=digest(STUDY/"wave6-plan.json")))
    specific={"opening":("opening_model.py","opening.pt","directional.py","goal_model.py","goal_data.dll"),
              "paired":("counterfactual_actor.py","vector_policy.py","paired-actor.pt","branch-actor.pt","goal_model.py","directional.py"),
              "switch":("physical_switch.py","physical-switch.pt","vector-actor.pt","branch-actor.pt","identity_model.py","identity.pt"),
              "grammar":("grammar_policy.py","grammar.dll","grammar.bin")}
    eligible=[];parameters={};selection={}
    for order,(family,(_,count)) in enumerate(choose_wave6.FAMILIES.items()):
        fit=choose_wave6.totals(family,"fit",count);pick=choose_wave6.totals(family,"pick",100)
        shortlist=choose_wave6.shortlist(family)
        if pick[0]["wins"]!=wins:raise ValueError(family)
        selection[family]={str(i):[fit[i]["wins"],pick[i]["wins"]] for i in shortlist}
        ranking=[(pick[i]["wins"],fit[i]["wins"]-fit[0]["wins"],-order,-i,family,i)
                 for i in shortlist if i and pick[i]["wins"]>=wins-1]
        if ranking:
            best=max(ranking);eligible.append(best)
            parameters[family]=pick[best[-1]]["parameters"]
    finalists=[[family,index] for *_,family,index in sorted(eligible,reverse=True)[:2]]
    files={"survey/"+name:digest(NEW/"survey"/name) for family,_ in finalists
           for name in (*specific[family],"composed.py","rescue_model.py")}
    registration=dict(candidates=finalists,files=files,parameters=parameters,selection=selection,
                      rule=digest(NEW/"wave6-plan.json"),heldout=digest(NEW/"fresh-development.json"))
    if wins==87:
        choose_wave6.main()
        if read(NEW/"wave6-candidates.json")!=registration:raise ValueError("Native W6 registration disagrees")
    else:
        # The plan sets a relative threshold. The native program inlines the historical 87/86.
        choose_wave6.put(NEW/"wave6-candidates.json",choose_wave6.encode(registration))


def pick(workers):
    spec=read(STUDY/"wave6-candidates.json")
    deps=set(spec["files"]) | {"wave6-plan.json","fresh-development.json","wave4/seal.json"}
    deps.update("survey/"+n for n in ("counterfactual_actor.py","vector_policy.py","paired-actor.pt","branch-actor.pt",
                                     "physical_switch.py","physical-switch.pt","identity_model.py","identity.pt"))
    for n in deps:
        source=OUT/"trained/opening.pt" if n=="survey/opening.pt" else PARENT_STUDY/n
        if not source.is_file() and n in ("wave6-plan.json","fresh-development.json"):
            source=STUDY/n
        link_input(source,NEW/n)
    with ProcessPoolExecutor(workers) as pool:
        for family in VECTORS:
            ids=list(range(len(import_module(VECTORS[family]).options())))
            train_stage(pool,family,"fit",ids,choose_wave6.FAMILIES[family][1])
            train_stage(pool,family,"pick",choose_wave6.shortlist(family),100)
        choose_for_parent()
        for family,i in read(NEW/"wave6-candidates.json")["candidates"]:
            train_stage(pool,family,"dev",[i],100)


def development_job(job):
    from runtime import env_for, MOVES, Status
    row,arms=job
    from grouped_search import clone
    policies=[scorer_cached(family,i) for family,i in arms]
    stack=[(env_for(row),(None,None),bytearray(),list(enumerate(policies)))]
    results={}
    while stack:
        env,pair,actions,active=stack.pop()
        while env.status==Status.RUNNING:
            view=env.view;groups={}
            for idx,policy in active:
                a=int(policy(view,pair).argmax());groups.setdefault(a,[]).append((idx,policy))
            pair=view.fuel_distance,view.repair_distance
            first,*others=groups.items()
            for action,other in others:
                branch=clone(env);branch.step(MOVES[action]);stack.append((branch,pair,actions+bytes([action]),other))
            action,active=first
            env.step(MOVES[action]);actions.append(action)
        for idx,_ in active:
            results[idx]=dict(id=row["name"],geometry=row["geometry"],tier=row["tier"],outcome=env.status.name,
                steps=env.steps,fuel_stops=env.refuels,repairs=env.repairs,actions=actions.hex())
    return results


@lru_cache(maxsize=5)
def scorer_cached(family,i):
    from fresh_compare import scorer
    return scorer(family,i)


def development(workers):
    arms=[("wave4",0)]+[tuple(p) for p in read(NEW/"wave6-candidates.json")["candidates"]]
    bank=STUDY/"development-new";manifest=read(bank/"manifest.json")
    link_input(bank/"manifest.json",NEW/"development-new/manifest.json")
    mismatches=[];without_reference=[];episodes=0
    with ProcessPoolExecutor(workers) as pool:
        for block,entry in manifest["banks"].items():
            link_input(bank/block,NEW/"development-new"/block)
            if digest(bank/block)!=entry["sha256"]:raise ValueError(block)
            rows=list(map(json.loads,(bank/block).read_bytes().splitlines()))
            batch=list(pool.map(development_job,[(r,arms) for r in rows],chunksize=1))
            for index,(family,i) in enumerate(arms):
                sub=Path("fresh-runs")/f"{family}-{i}"/block
                (NEW/sub).parent.mkdir(parents=True,exist_ok=True)
                records=[r[index] for r in batch]
                (NEW/sub).write_bytes(b"".join(json.dumps(r,separators=(",",":")).encode()+b"\n" for r in records))
                if (STUDY/sub).is_file():
                    old=list(map(json.loads,(STUDY/sub).read_bytes().splitlines()))
                    mismatches.extend(f"{sub}:{a['id']}" for a,b in zip(records,old,strict=True) if a!=b)
                else:
                    without_reference.append(str(sub))
                episodes+=len(records)
            print(block,episodes,"differ",len(mismatches),flush=True)
    compare_wave6.main(6)
    save(NEW/"selection-check.json",dict(episodes_development=episodes,differences=mismatches,without_reference=without_reference,
          candidate_registration_identical=read(NEW/"wave6-candidates.json")==read(STUDY/"wave6-candidates.json"),
          decision_identical=read(NEW/"wave6-decision.json")==read(STUDY/"wave6-decision.json")))


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("stage",choices=("pick","development"));p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if not (OUT/"rollback.zip").is_file():raise ValueError("Missing W6 rollback")
    {"pick":pick,"development":development}[args.stage](args.workers)
