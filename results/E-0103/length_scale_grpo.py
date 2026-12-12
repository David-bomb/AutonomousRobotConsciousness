"""Отделить вес разницы длин внутри успешной группы от вознаграждения за финиш."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import early_family39 as early
import leader_family as original
import measure
import night
import objectives
from family_report import publish
from frontier_data import FOLDER
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, course, digest, read
from retry_candidates import OUT as BANK
from retry_course import RetrySchedule

OUT = HERE / "length-scale-grpo"
BASE4 = "side-choice-prior-2048"
POOLED = (4096, 16384, 65536)
FLOORS = (.025, .10)


def scaled(rewards, method, key, history, floor):
    assert method == "grpo"
    original_values = objectives.advantages(rewards, method, key, history)
    m = sum(rewards)/len(rewards)
    std = math.sqrt(sum((r-m)**2 for r in rewards)/len(rewards))
    if std >= floor or min(rewards) == max(rewards):
        return original_values
    return [(r-m)/(floor+1e-4) for r in rewards]


def register():
    spec = dict(code=digest(Path(__file__)), objectives=digest(HERE/"objectives.py"), pooled=digest(HERE/"pooled_groups.py"),
                donor38=digest(early.PARENT/"weights.pt"), donor39=digest(early.LEADER/"weights.pt"),
                native=digest(FOLDER/"train.json"), previous=digest(HERE/"side-passage-student/complete.json"),
                matrix=digest(early.OUT/"registration.json"), device="cuda", floors=FLOORS, seed=SEED,
                design="Separate GRPO ablation, independently of the unmodified paper matrix. Keep the environment "
                       "return and G-way centering. Use max(population group std, floor)+1e-4 in the denominator. "
                       "A mixed finish group for G<=32 has std at least .85*sqrt(G-1)/G, above .10. A group of "
                       "successes in [.85,1] has std <=.075. Thus .10 attenuates only within-success length signals, "
                       "preserves their order, and leaves every finish-versus-failure advantage bit-for-bit unchanged. "
                       "On the existing 38 start compare floors .025 and .10 to exact original G4x16 control at "
                       "4096/16384/65536. Continue the best floor to 131072 and repeat it versus the matched original "
                       "on seed+1 through its best point if it beats 39 or gains >=3 against control on two budgets. "
                       "After the early39 paper matrix, compare floor .10 versus exactly its ordinary GRPO at G16 "
                       "and G32 from online39 on the same curriculum through 1024/4096/16384. If it beats 39 and "
                       "its same-budget control, repeat both on seed+1 up to that point. All controls preserve original "
                       "intermediate freeze boundaries. Report the independently changing actual ride/step/Adam counts.")
    course.register(OUT/"registration.json",spec)
    return spec


def check():
    spec=register()
    by_seed={}
    for seed, count in ((SEED,4),(SEED+1,1)):
        parent=HERE/"runs"/f"grpo-g4-{BASE4}-s{seed}-elite-transfer"
        groups=[json.loads(line) for line in (parent/"groups.jsonl").read_text(encoding="utf-8").splitlines()]
        by_budget={}
        for b in (*POOLED,131072)[:count]:
            limit=read(parent/str(b)/"summary.json")["groups"]
            kinds=defaultdict(list)
            for g in groups[:limit]:
                values=[v["actual_return"] for v in g["rides"]]
                assert all(r==0. or .85-1e-9<=r<=1 for r in values)
                base=objectives.advantages(values,"grpo",None,{})
                out=[scaled(values,"grpo",None,{},f) for f in FLOORS]
                if 0<g["wins"]<len(values):
                    assert all(v==base for v in out)
                    kind="mixed"
                elif not g["varying"]:
                    assert all(all(abs(a)<1e-9 for a in v) for v in [base,*out])
                    kind="flat"
                else:
                    assert g["wins"]==4 and all(all(a*q>=0 for a,q in zip(base,v)) for v in out)
                    kind="length"
                kinds[kind].append([sum(map(abs,v)) for v in [base,*out]])
            by_budget[b]={k:dict(groups=len(arr),absolute_advantage=[sum(s) for s in zip(*arr)],
                                  median_group_l1=[median(s) for s in zip(*arr)]) for k,arr in kinds.items()}
        by_seed[seed]=by_budget
    for g in (4,16,32):
        for n in range(1,g):
            for hi in (.85,1.):
                v=[hi]*n+[0.]*(g-n)
                assert all(scaled(v,"grpo",None,{},f)==objectives.advantages(v,"grpo",None,{}) for f in FLOORS)
        assert all(scaled([v]*g,"grpo",None,{},.10)==[0.]*g for v in (0.,1.))
        assert scaled([.91]*g,"grpo",None,{},.10)==objectives.advantages([.91]*g,"grpo",None,{})
    assert by_seed[SEED][4096]["length"]["groups"]==12 and by_seed[SEED][4096]["mixed"]["groups"]==16
    course.register(OUT/"check.json",dict(code=spec["code"], historical=by_seed,
                    mixed_lower_bound_G32=.85*math.sqrt(31)/32,success_only_max_std=.075))
    print("Within-success advantage mass 38 to 39",by_seed[SEED][4096],flush=True)


def point(group, floor, budget, seed, pools, rows):
    shared = group==4
    source = early.PARENT if shared else early.LEADER
    base = BASE4 if shared else "early-online39"
    origin = base if floor==0 else f"{base}-scale{round(floor*1000):03}"
    cfg=dict(method="grpo",group=group,origin=origin,course="elite-transfer" if shared else original.FRONT,
             seed=seed,budget=budget,learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),
             source_weights=digest(source/"weights.pt"))
    if shared:
        dec=BANK/"decisions/uniform-diagnostic.json"
        cfg.update(starts_per_batch=WIDTH,selection_file=dec.name,selection_sha=digest(dec))
    else:
        cfg.update(achieved_bank=digest(original.MAPS/"train.json"),frontier=digest(original.OUT/"calibration-result.json"))
    if floor:
        cfg["advantage_std_floor"]=floor
    init=measure.initialize
    def initialize(name, selected_seed):
        assert name==origin
        learner=init("grpo",selected_seed)
        learner.net.load_state_dict(torch.load(source/"weights.pt",map_location="cuda",weights_only=True)["state"])
        for opt in learner.optim.param_groups: opt["lr"]=cfg["learning_rate"]
        return learner
    def adv(v,m,k,h):
        return scaled(v,m,k,h,floor) if floor else objectives.advantages(v,m,k,h)
    with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize), \
         patch.object(night,"advantages",adv),patch.object(night,"fit",fit_pooled if shared else objectives.fit):
        s=night.run(cfg,pools,rows,RetrySchedule if shared else original.NativeFamilySchedule)
    assert s["config"]==cfg
    assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(source/"dev/rides.json")
    if s["dev"]>=50: night.verify_candidate(cfg,s)
    publish()
    return dict(group=group,floor=floor,budget=budget,seed=seed,folder="runs/"+night.key(cfg)+"/"+str(budget),
                **{k:s[k] for k in ("dev","stage","commands","updates","groups","bumps","weights")})


def main():
    spec=register()
    assert read(OUT/"check.json")["code"]==spec["code"] and (early.OUT/"complete.json").exists()
    assert torch.cuda.is_available()
    banks=read(HERE/"train-pools.json")
    banks.update(read(FOLDER/"train.json"))
    full=dict(banks,**{"goal-"+k:v for k,v in read(original.MAPS/"train.json").items()})
    points={}
    def run(g,f,b,s=SEED):
        if (HERE/"verified-target.json").exists(): return True
        key=g,f,b,s
        if key not in points:
            pools=banks if g==4 else full
            rows={r["task_id"]:r for pool in pools.values() for r in pool}
            points[key]=point(g,f,b,s,pools,rows)
        return (HERE/"verified-target.json").exists()
    rank=lambda q:(q["dev"],q["stage"],-q["bumps"],-q["budget"])
    for b in POOLED:
        for f in (0.,*FLOORS):
            if run(4,f,b): return
    best=max((r for r in points.values() if r["floor"]),key=rank)
    f=best["floor"]
    if best["dev"]>39 or sum(points[4,f,b,SEED]["dev"]>=points[4,0.,b,SEED]["dev"]+3 for b in POOLED)>=2:
        for floor in (0.,f):
            if run(4,floor,131072): return
        peak=max((r for r in points.values() if r["floor"]==f),key=rank)
        for b in (*POOLED,131072):
            for floor in (0.,f):
                if run(4,floor,b,SEED+1): return
            if b==peak["budget"]: break
    for g in (16,32):
        for b in early.EARLY:
            for f in (0.,.10):
                if run(g,f,b): return
        candidates=[points[g,.10,b,SEED] for b in early.EARLY
                    if points[g,.10,b,SEED]["dev"]>max(39,points[g,0.,b,SEED]["dev"])]
        if candidates:
            peak=max(candidates,key=rank)
            for b in early.EARLY:
                for f in (0.,.10):
                    if run(g,f,b,SEED+1): return
                if b==peak["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=list(points.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
