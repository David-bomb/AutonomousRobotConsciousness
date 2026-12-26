"""Drive the fixed composition and its three individual ablations through independent complete mazes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import importlib
from itertools import product
import json
import sys
from prepare_wave3 import HERE,ROOT,SURVEY,DIP,digest,encode,put
from composition_entry import verify_sources,modules,proposals,combine,load,MODULE

MEMBERS=("origin","capacity","h24")
METHODS=("w9",*MEMBERS,"combined")
REG=HERE/"composition-registration.json"


def registration():
    folder=HERE/"composition-hold"
    spec=dict(sources=verify_sources(),entry=digest(HERE/"composition_entry.py"),plan=digest(HERE/"composition-plan.json"),
              banks=digest(folder/"manifest.json"),separation=digest(HERE/"extra-map-separation-composition.json"),
              concurrent=digest(folder/"concurrent-separation.json"),
              runner=digest(HERE/"composition_trials.py"),parent=digest(DIP/"wave9/seal.json"))
    put(REG,encode(spec))
    return spec


def environment():
    sys.path.insert(0,str(SURVEY))
    from clone_wave4 import env_for,MOVES,Status
    from grouped_search import clone
    return env_for,MOVES,Status,clone


def audit_entry():
    from closed_branch_pilot import source
    env_for,moves,status,_=environment()
    origin,paired,belief=modules()
    origin_api=importlib.import_module(MODULE+"origin.inverse-history.inverse_entry")
    hist=Counter()
    for base in range(8):
        for tri in product(range(8),repeat=3):
            scores=[sum(x==a and a!=base for x in tri) for a in range(8)]
            answer=scores.index(max(scores)) if scores.count(max(scores))==1 else base
            assert combine(base,tri)==answer
    for i in range(300):
        row=json.loads(source()[i]);env=env_for(row);pair=(None,None)
        independent=[origin_api.load((DIP/"origin/inverse-history/selection.json").read_bytes()),
                     paired.load(),belief.load((DIP/"belief-rollout/closed-loop-worlds/h24-selection.json").read_bytes())]
        composed=load(REG.read_bytes())
        for step in range(128):
            if env.status!=status.RUNNING:break
            v=env.view;actual=proposals(v,pair,MEMBERS)
            ablation=[int(c.scores(v).argmax()) for c in independent]
            assert ablation==[actual[k] for k in MEMBERS],(i,step,actual,ablation)
            assert int(composed.scores(v).argmax())==combine(actual["w9"],ablation)
            for k,a in zip(MEMBERS,ablation):hist[k]+=int(a!=actual["w9"])
            hist["verified_states"]+=1;pair=(v.fuel_distance,v.repair_distance);env.step(moves[actual["w9"]])
            if env.refuels and env.repairs:break
        hist["maps"]+=1
        if hist["maps"]>=12 and min(hist[k] for k in MEMBERS)>=1:break
    assert hist["verified_states"]>128 and min(hist[k] for k in MEMBERS)>0,hist
    put(HERE/"composition-api.json",encode(dict(checks=hist,registration=digest(REG),votes_checked=8**4)))
    print(hist,flush=True)


def trial(job):
    block,index=job
    path=HERE/"composition-runs"/str(block)/f"{index:03}.json";path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return
    env_for,moves,status,clone=environment()
    row=json.loads((HERE/"composition-hold"/f"block-{block}.jsonl").read_bytes().splitlines()[index])
    stack=[(env_for(row),(None,None),bytearray(),list(METHODS),[])];runs={}
    while stack:
        env,pair,seq,ids,edits=stack.pop()
        while env.status==status.RUNNING:
            v=env.view;need=MEMBERS if "combined" in ids else [k for k in ids if k!="w9"]
            acts=proposals(v,pair,need);own=acts["w9"]
            if "combined" in ids:
                choices=[acts[k] for k in MEMBERS]
                acts["combined"]=combine(own,choices)
                if any(a!=own for a in choices):edits.append([env.steps,own,*choices,acts["combined"]])
            branches={}
            for k in ids:branches.setdefault(acts[k],[]).append(k)
            pair=(v.fuel_distance,v.repair_distance);items=list(branches.items())
            for a,group in items[1:]:
                child=clone(env);child.step(moves[a]);log=seq.copy();log.append(a)
                stack.append((child,pair,log,group,edits.copy() if "combined" in group else []))
            a,ids=items[0];seq.append(a);env.step(moves[a])
        for k in ids:
            runs[k]=dict(outcome=env.status.name,actions=seq.hex(),steps=env.steps,refuels=env.refuels,repairs=env.repairs)
            if k=="combined":runs[k]["proposals"]=edits
    put(path,encode(dict(geometry=row["geometry"],registration=digest(REG),runs=runs)))


def summarize():
    from audit_fuel_gradient import Board,Trip
    blocks=[];files=[];replayed=0
    for block in (1,2):
        score={k:Counter() for k in METHODS};counts=Counter()
        raw=(HERE/"composition-hold"/f"block-{block}.jsonl").read_bytes().splitlines()
        for j,line in enumerate(raw):
            row=json.loads(line);b=Board(row);p=HERE/"composition-runs"/str(block)/f"{j:03}.json"
            r=json.loads(p.read_bytes());files.append(p)
            assert r["geometry"]==row["geometry"] and r["registration"]==digest(REG)
            runs=r["runs"];seen={};w9=runs["w9"]["outcome"]=="SUCCESS"
            for k in METHODS:
                a=runs[k];s=a["actions"]
                if s not in seen:
                    t=Trip(b)
                    for act in bytes.fromhex(s):t.step(act)
                    replayed+=t.n;seen[s]=t
                t=seen[s];assert (t.status,t.n,t.services["F"],t.services["R"])==(a["outcome"],a["steps"],a["refuels"],a["repairs"])
                success=t.status=="SUCCESS"
                score[k].update(success=int(success),gain=int(success and not w9),loss=int(w9 and not success))
            for step,own,*other in runs["combined"]["proposals"]:
                choices=other[:3];chosen=other[3]
                assert combine(own,choices)==chosen==bytes.fromhex(runs["combined"]["actions"])[step]
                counts["proposals"]+=1
                counts["conflicting"]+=int(len({a for a in choices if a!=own})>1)
                counts["multiple"]+=int(sum(a!=own for a in choices)>1)
        blocks.append(dict(scores=score,events=counts))
    delta=[s["scores"]["combined"]["success"]-s["scores"]["w9"]["success"] for s in blocks]
    # Two distinct subdirectories intentionally have the same per-block file names.
    from zipfile import ZipFile,ZIP_DEFLATED
    target=HERE/"composition-physical-trips.zip"
    if not target.exists():
        with ZipFile(target,"w",compression=ZIP_DEFLATED) as z:
            for p in files:z.write(p,p.relative_to(HERE/"composition-runs"))
    with ZipFile(target) as z:
        for p in files:assert z.read(p.relative_to(HERE/"composition-runs").as_posix())==p.read_bytes()
    record=dict(blocks=blocks,qualified=sum(delta)>=4 and min(delta)>=0,registration=digest(REG),
                independently_replayed_actions=replayed,archive=digest(target))
    put(HERE/"composition-decision.json",encode(record));print(record,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("register","audit","run","decide"))
    parser.add_argument("--workers",type=int,default=2);args=parser.parse_args()
    if args.stage=="register":registration()
    elif args.stage=="audit":audit_entry()
    elif args.stage=="decide":summarize()
    else:
        assert json.loads((HERE/"composition-api.json").read_bytes())["registration"]==digest(REG)
        with ProcessPoolExecutor(args.workers) as pool:
            for j,_ in enumerate(pool.map(trial,[(k,i) for i in range(100) for k in (1,2)],chunksize=1)):
                if j%25==24:print(j+1,flush=True)
        summarize()
