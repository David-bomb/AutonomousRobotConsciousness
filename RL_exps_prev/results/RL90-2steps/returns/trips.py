"""Counterfactual physical rollouts with deterministic continuation from cloned prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import random
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("DIPLOM_ROOT", "C:/Users/David/University/Diplom")).resolve()
sys.path[:0] = [str(ROOT), str(HERE.parent / "departure")]
import numpy as np
import torch
from maze.grid import destination
from maze.environment import Environment, Status
from maze.levels import Level
from maze.interface import Move
from departure_v2 import load as load_departure

torch.set_num_threads(1)
MOVES = tuple(Move)
MODEL = ROOT / "results/verification-rl80/wave3-conservative/model.pt"
DATA = ROOT / "results/E-0016/data"

def banks(split):
    if split in ("fresh","fresh-next","fresh-final"):
        return [json.loads(s) for s in (HERE/(split+"-train.jsonl")).read_bytes().splitlines()]
    bank = "dev" if split == "dev" else "train"
    rows = [json.loads(line) for line in (DATA / (bank + ".jsonl")).read_bytes().splitlines()]
    if split != "dev":
        rows = [r for r in rows if (int(r["name"].split("-")[1]) % 100 in range(6)) == (split == "fit")]
    return sorted(rows, key=lambda r: hashlib.sha256(("return-924178:" + r["geometry"]).encode()).hexdigest())

@lru_cache(maxsize=1)
def models():
    mod = import_module("results.E-0016.prev-two.cautious_policy")
    return mod.load(MODEL.read_bytes()), load_departure()

def clone(env):
    branch = copy(env)
    branch._memory = copy(env._memory)
    return branch

def pair(view):
    return view.fuel_distance, view.repair_distance

def legal_actions(v):
    return tuple(i for i, m in enumerate(MOVES) if destination(v.memory, v.position, m) is not None)

def incumbent(v, hist):
    base, depart = models()
    scores = depart.decide(v, hist)
    if scores is not None:
        return int(scores.argmax()), True
    base.previous = hist
    return MOVES.index(base.choose(v)), False

def play(job):
    row, mode, configs = job
    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    start = Environment(level, health_period=2)
    decisions = {}
    suffix = {}
    backbone = None
    if mode=="gather2":
        from scorer import make_override
        backbone=make_override(configs[0])
    def act(env, hist):
        key = env.view, hist
        if key not in decisions:
            a,late=incumbent(*key)
            if backbone and not late and len(legal_actions(env.view))>1:
                a=backbone(env.view,hist,a)
            decisions[key] = a,late
        return decisions[key]
    def ride(env, hist, override=None, capture=False):
        actions = []
        activated = None
        samples = []
        changes = []
        while env.status is Status.RUNNING:
            v = env.view
            a, late = act(env, hist)
            if late and activated is None:
                activated = env.steps
            if not late and len(legal_actions(v)) >= 2:
                if capture:
                    samples.append((env.steps, clone(env), hist, a))
                if override:
                    alt = override(v, hist, a)
                    if a != alt:
                        changes.append([env.steps, a, alt])
                        a = alt
            env.step(MOVES[a])
            hist = pair(v)
            actions.append(str(a))
        result = dict(status=env.status.name, steps=env.steps, activated=activated,
                      actions="".join(actions), fuel=env.fuel, health=env.health,
                      refuels=env.refuels, repairs=env.repairs, changes=changes)
        return result, samples
    if mode=="eval":
        from scorer import make_override
        policies={name:make_override(name) for name in configs}
        policies["baseline"]=None
        outcomes={}
        def shared_ride(env,hist,names,actions,changes,activated):
            # Exact common prefixes are stepped once. Only divergent decisions
            # allocate a new snapshot and an independent physical continuation.
            while env.status is Status.RUNNING:
                view=env.view
                own,late=act(env,hist)
                if late and activated is None:
                    activated=env.steps
                groups={}
                early=not late and len(legal_actions(view))>1
                for name in names:
                    fn=policies[name]
                    a=fn(view,hist,own) if early and fn else own
                    groups.setdefault(a,[]).append(name)
                hist=pair(view)
                if len(groups)>1:
                    for a,cluster in groups.items():
                        child=clone(env)
                        child.step(MOVES[a])
                        edits=changes+([[env.steps,own,a]] if a!=own else [])
                        shared_ride(child,hist,cluster,actions+[str(a)],edits,activated)
                    return
                a=next(iter(groups))
                actions.append(str(a))
                if a!=own:
                    changes.append([env.steps,own,a])
                env.step(MOVES[a])
            result=dict(status=env.status.name,steps=env.steps,activated=activated,
                        actions="".join(actions),fuel=env.fuel,health=env.health,
                        refuels=env.refuels,repairs=env.repairs,changes=changes)
            outcomes.update(dict.fromkeys(names,result))
        shared_ride(start,(None,None),list(policies),[],[],None)
        return dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],
                    baseline=outcomes.pop("baseline"),trips=outcomes)
    baseline, samples = ride(clone(start), (None, None), capture=mode in ("gather","gather2"))
    record = dict(name=row["name"], geometry=row["geometry"], tier=row["tier"], baseline=baseline)
    if backbone:
        record["continuation"]=configs[0]
    # Every failure is retained. Controls are selected deterministically, independent of geometry features.
    rng = random.Random(int(row["geometry"][:12], 16))
    if baseline["status"] == "SUCCESS" and rng.random() > 0.47:
        samples = []
    def importance(sample):
        _, env, hist, a = sample
        v = env.view
        legal = legal_actions(v)
        # Oversample genuine choices and states just before a required decrease.
        margin = min(v.fuel-v.fuel_distance, 2*v.health-v.repair_distance)
        second=(mode=="gather2")*(env.refuels+env.repairs>0)
        return rng.random() + .5*(len(legal)>=3) + .32*(margin<=4) + .24*(env.steps==0) + .75*second
    quota = 14 if baseline["status"] != "SUCCESS" else 5
    samples = sorted(sorted(samples, key=importance, reverse=True)[:quota], key=lambda s:s[0])
    decisions_count = len(decisions)
    record["branches"] = []
    for step, origin, hist, own in samples:
        branches = {}
        for a in legal_actions(origin.view):
            if a == own:
                branches[str(a)] = [baseline["status"], baseline["activated"], baseline["actions"][step:]]
                continue
            env = clone(origin)
            env.step(MOVES[a])
            prior = pair(origin.view)
            visited = []
            seq = [str(a)]
            handover = None
            while env.status is Status.RUNNING:
                key = env.view, prior, env.steps
                if key in suffix:
                    status, future_handover, tail = suffix[key]
                    seq += tail
                    if handover is None:
                        handover = future_handover
                    break
                next_a, late = act(env, prior)
                visited.append((key, len(seq), late))
                if late and handover is None:
                    handover = env.steps
                prior = pair(env.view)
                env.step(MOVES[next_a])
                seq.append(str(next_a))
            else:
                status, future_handover = env.status.name, None
            path = "".join(seq)
            for key, idx, late in reversed(visited):
                if late:
                    future_handover = key[-1]
                suffix[key] = (status, future_handover, path[idx:])
            branches[str(a)] = [status, handover, path]
        record["branches"].append(dict(step=step, own=own, outcomes=branches))
    record["decisions"] = len(decisions)
    record["baseline_decisions"] = decisions_count
    return record

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gather","gather2","eval"])
    ap.add_argument("split", choices=["fit", "hold", "dev","fresh","fresh-next","fresh-final"])
    ap.add_argument("output")
    ap.add_argument("n", type=int)
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--prioritize-from")
    ap.add_argument("--prioritize-n",type=int,default=200)
    args = ap.parse_args()
    if args.mode in ("gather","gather2") and args.split != "fit":
        raise ValueError("Training branches can only be collected in fit.")
    if args.mode=="gather2" and len(args.configs)!=1:
        raise ValueError("A single frozen continuation scorer is required.")
    dest = HERE/args.output
    existing = [json.loads(s) for s in dest.read_bytes().splitlines()] if dest.exists() else []
    completed = {r["geometry"] for r in existing}
    rows = banks(args.split)
    if args.prioritize_from:
        if args.split!="fit":
            raise ValueError("Prioritization requires train.")
        known=[json.loads(s) for s in (HERE/args.prioritize_from).read_bytes().splitlines()][:args.prioritize_n]
        # A matched successful control for every failed geometry, within the same
        # tier and in stable training order. Remaining geometries follow these.
        controls=[]
        for tier in ("H1","H2","H3","H4"):
            failed=[r["geometry"] for r in known if r["tier"]==tier and r["baseline"]["status"]!="SUCCESS"]
            ok=[r["geometry"] for r in known if r["tier"]==tier and r["baseline"]["status"]=="SUCCESS"]
            controls.extend(zip(failed,ok))
        controls.sort(key=lambda pair_:pair_[0])
        ranks={g:i for i,g in enumerate(z for pair_ in controls for z in pair_)}
        rows.sort(key=lambda r:ranks.get(r["geometry"],len(ranks)))
    rows=rows[args.offset:args.offset+args.n]
    jobs = [(r,args.mode,args.configs) for r in rows if r["geometry"] not in completed]
    with ProcessPoolExecutor(args.workers) as executor, dest.open("a", encoding="utf8") as out:
        for r in executor.map(play, jobs, chunksize=1):
            out.write(json.dumps(r, separators=(",",":"))+"\n")
            out.flush()
            existing.append(r)
            if len(existing)%8 == 0:
                print(len(existing), "finish", sum(x["baseline"]["status"]=="SUCCESS" for x in existing),
                      "branchpoints", sum(len(x.get("branches",[])) for x in existing), flush=True)

if __name__ == "__main__":
    main()
