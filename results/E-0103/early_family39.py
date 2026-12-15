"""Проверить шесть потерь до прежнего первого бюджета на новой подтверждённой онлайн-политике."""
from pathlib import Path
from unittest.mock import patch
import torch
import leader_family as original
import measure
import night
from family_report import publish
from protocol import HERE,METHODS,SEED,course,digest,read
from side_passage_student import OUT as PREP

OUT=HERE/"early-family39"
LEADER=HERE/"runs/grpo-g4-side-choice-prior-2048-s95002-elite-transfer/4096"
PARENT=PREP/"prior/models/warm/2048"
ORIGINS={"early-online39":LEADER,"early-prep38":PARENT}
EARLY=(1024,4096,16384)


def register():
    base=original.register()
    m=read(HERE/"family34-matched/complete.json")
    assert m["outcomes"] and read(PREP/"online-39.json")["weights"]==digest(LEADER/"weights.pt")
    for path,score in ((LEADER,39),(PARENT,38)):
        r=read(path/"dev-native-cpu-replay.json")
        assert r["all_records_equal"] and r["dev"]==score and r["weights"]==digest(path/"weights.pt")
    spec=dict(code=digest(Path(__file__)),earlier=digest(HERE/"family34-matched/complete.json"),
              source=digest(PREP/"online-39.json"),weights={k:digest(f/"weights.pt") for k,f in ORIGINS.items()},
              training=digest(original.OUT/"training-registration.json"),frontier=digest(original.OUT/"calibration-result.json"),
              losses=digest(HERE/"objectives.py"),seed=SEED,device="cuda",methods=METHODS,groups=[16,32],budgets=EARLY,
              design="Start all six original GRPO/LLDS/SAPO/GSPO/DCPO/DAPO methods from the independently reproduced "
              "online39. Keep the exact native frontier data, one-start groups, sampler, failed-task retry, paper "
              "objectives, fresh Adam lr .000025 and T=.25 as the matched 34 series, whose earliest measurement "
              "was at 65536. Interleave each budget 1024/4096/16384 across all warm arms. Freeze only at a natural "
              "completed group and record actual commands/updates and identical-collector overshoot. For each G select "
              "the best non-GRPO across early budgets by dev, stage, lower bumps, earlier budget, then repeat its "
              "method and GRPO on the same prep38 before the GRPO that produced 39. Check both at G16/G32 from a "
              "true scratch start through 16384, reusing an archived cell only if the task/seed/budget/config are "
              "identical. For each G extend best non-GRPO and matching GRPO from 39 to 65536 if either warm arm "
              "beats 39 at an early budget. Repeat the best above39 and matched GRPO or best alternative on seed+1 "
              "through that early or extended budget. The existing G4 x16 route is an external reference, not a "
              "loss-only control. A single native dev50 undergoes independent replay and stops the entire series.")
    course.register(OUT/"registration.json",spec)
    return spec,base


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    spec,base=register()
    assert torch.cuda.is_available()
    pools=read(HERE/"train-pools.json")
    pools.update(read(original.FOLDER/"train.json"))
    pools.update({"goal-"+k:v for k,v in read(original.MAPS/"train.json").items()})
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    old=measure.initialize
    def initialize(origin,seed):
        assert origin=="early-scratch-control" or origin in ORIGINS
        learner=old("grpo" if origin in ORIGINS else "scratch",seed)
        if origin in ORIGINS:
            learner.net.load_state_dict(torch.load(ORIGINS[origin]/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups:
            g["lr"]=base["lr"]
        return learner
    points={}
    def point(m,g,name,b,seed=SEED):
        key=m,g,name,b,seed
        if key in points:
            return False
        cfg=dict(method=m,group=g,origin=name,course=original.FRONT,seed=seed,budget=b,learning_rate=base["lr"],
                 family_bank=base["native"],achieved_bank=base["achieved"],frontier=spec["frontier"])
        if name in ORIGINS:
            cfg["source_weights"]=spec["weights"][name]
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize):
            r=night.run(cfg,pools,rows,original.NativeFamilySchedule)
        assert cfg==r["config"]
        reference=ORIGINS.get(name,HERE/"baselines"/f"scratch-{seed}")
        assert read(HERE/"baselines"/f"{name}-{seed}"/"dev/rides.json")==read(reference/"dev/rides.json")
        folder=HERE/"runs"/night.key(cfg)/str(b)
        points[key]=dict(method=m,group=g,origin=name,seed=seed,budget=b,receipt=digest(folder/"summary.json"),
                         **{k:r[k] for k in ("dev","stage","bumps","weights","commands","updates","groups")})
        if r["dev"]>=50:
            night.verify_candidate(cfg,r)
        publish()
        return (HERE/"verified-target.json").exists()
    rank=lambda q:(q["dev"],q["stage"],-q["bumps"],-q["budget"])
    for b in EARLY:
        for g in (16,32):
            for m in METHODS:
                if point(m,g,"early-online39",b):
                    return
    selected={}
    for g in (16,32):
        group=[q for q in points.values() if q["group"]==g and q["origin"]=="early-online39"]
        alt=max((q for q in group if q["method"]!="grpo"),key=rank)["method"]
        selected[g]=alt
        for b in EARLY:
            for m in ("grpo",alt):
                if point(m,g,"early-prep38",b):
                    return
        if any(q["dev"]>39 for q in group if q["method"] in (alt,"grpo")):
            for m in ("grpo",alt):
                if point(m,g,"early-online39",65536):
                    return
    warm=[q for q in points.values() if q["origin"]=="early-online39"]
    peak=max(warm,key=rank)
    if peak["dev"]>39:
        g,m=peak["group"],peak["method"]
        control="grpo" if m!="grpo" else selected[g]
        for b in (*EARLY,65536):
            for method in (m,control):
                if point(method,g,"early-online39",b,SEED+1):
                    return
            if b==peak["budget"]:
                break
    # Distinct output name prevents rewinding an existing scratch optimizer. Initialization and decks stay identical.
    for b in EARLY:
        for g in (16,32):
            for m in ("grpo",selected[g]):
                if point(m,g,"early-scratch-control",b):
                    return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),selected=selected,outcomes=list(points.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
