"""Сопоставить шесть потерь после переноса 28→34 на прежних картах при равном бюджете."""
from pathlib import Path
from unittest.mock import patch
import torch

from archive_achieved_peak import PARENT
from family_report import publish
import leader_family as old
import measure
import night
from protocol import HERE, METHODS, SEED, course, digest, read

OUT=HERE/"family34-matched"
WARM="family34-matched"
SHORT=old.SHORT


def register():
    base=old.register()
    idx=read(old.OUT/"complete.json")["outcomes"]
    proof=read(PARENT/"dev-native-cpu-replay.json")
    assert proof["dev"]==34 and proof["weights"]==digest(PARENT/"weights.pt")
    refs={}
    for g in (16,32):
        for m in METHODS:
            c=next(p for p in idx if p["method"]==m and p["group"]==g and p["origin"]==old.WARM and
                   p["sampler"]==old.FRONT and p["seed"]==SEED and p["budget"]==SHORT)
            refs[f"{m}-{g}"]=dict(dev=c["dev"],stage=c["stage"],weights=c["weights"])
    assert base["method_code"]==digest(HERE/"objectives.py")
    spec=dict(code=digest(Path(__file__)),original=digest(old.OUT/"training-registration.json"),
              outcome=digest(old.OUT/"complete.json"),reference=refs,weights=proof["weights"],
              check=digest(old.OUT/"schedule-check.json"),loss_checks=digest(HERE/"objective-check.json"),
              seed=SEED,device="cuda",group=[16,32],methods=METHODS,budgets=[SHORT,old.MID,old.LONG],
              design="For each original one-start GRPO/LLDS/SAPO/GSPO/DCPO/DAPO implementation and G16/G32, change only donor28 to donor34 with fresh Adam. Reuse exactly the prior train bank, immutable 28-calibrated priority strata, full native source resources, geometry decks, per-method update rule, T=.25, lr=.000025, and 65536-command budget. Repeat failures react to each policy. Both G values also run uniform native GRPO. Separately report final scores, gains from the starting score, and same-loss/size/budget differences against archived 28 donors.",
              extension="At each G take best non-GRPO short and its GRPO directed and uniform controls to 131072 and 262144 if either directed score reaches 32 or its own matched 28 starting-weight short is beaten by at least three. If neither G qualifies, run best non-GRPO plus its two GRPO controls once to 131072. Check the winning non-GRPO method from scratch at both sizes against scratch GRPO, reusing byte-identical old cells. If a warm point exceeds 34, repeat its method and directed GRPO (uniform when winner is directed GRPO) on seed+1 through peak budget. A true verified native dev50 stops immediately.")
    course.register(OUT/"registration.json",spec)
    return spec,base


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec,base=register()
    assert torch.cuda.is_available()
    pool=read(HERE/"train-pools.json")
    pool.update(read(old.FOLDER/"train.json"))
    pool.update({"goal-"+k:v for k,v in read(old.MAPS/"train.json").items()})
    rows={r["task_id"]:r for group in pool.values() for r in group}
    frontier=digest(old.OUT/"calibration-result.json")
    initial=measure.initialize
    def initialize(origin,seed):
        assert origin in (WARM,"scratch")
        learner=initial("scratch" if origin=="scratch" else "grpo",seed)
        if origin==WARM:
            learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups: g["lr"]=base["lr"]
        return learner
    points={}
    def point(m,g,origin,sampler,seed,b):
        key=m,g,origin,sampler,seed,b
        if key in points: return points[key]
        cfg=dict(method=m,group=g,origin=origin,course=sampler,seed=seed,budget=b,learning_rate=base["lr"],
                 family_bank=base["native"],achieved_bank=base["achieved"],frontier=frontier)
        folder=HERE/"runs"/night.key(cfg)/str(b)
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize):
            result=night.run(cfg,pool,rows,old.NativeFamilySchedule)
        assert cfg==result["config"]
        if origin==WARM:
            assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        row=dict(method=m,group=g,origin=origin,sampler=sampler,seed=seed,budget=b,dev=result["dev"],stage=result["stage"],
                 bumps=result["bumps"],updates=result["updates"],commands=result["commands"],weights=result["weights"],
                 receipt=digest(folder/"summary.json"))
        if origin==WARM and sampler==old.FRONT and b==SHORT and seed==SEED:
            row["matched28_dev"]=spec["reference"][f"{m}-{g}"]["dev"]
        points[key]=row
        if result["dev"]>=50: night.verify_candidate(cfg,result)
        publish()
        return row
    stop=lambda:(HERE/"verified-target.json").exists()
    rank=lambda p:(p["dev"],p["stage"],-p["bumps"],-p["budget"])
    for g in (16,32):
        for m in METHODS:
            point(m,g,WARM,old.FRONT,SEED,SHORT)
            if stop(): return
        point("grpo",g,WARM,old.UNIFORM,SEED,SHORT)
        if stop(): return
    best={}
    extend={}
    for g in (16,32):
        alt=max((r for r in points.values() if r["group"]==g and r["method"]!="grpo"),key=rank)
        best[g]=alt["method"]
        direct=points["grpo",g,WARM,old.FRONT,SEED,SHORT]
        if any(q["dev"]>=32 or q["dev"]>=q["matched28_dev"]+3 for q in (alt,direct)):
            extend[g]=(old.MID,old.LONG)
        for m in (best[g],"grpo"):
            point(m,g,"scratch",old.FRONT,SEED,SHORT)
            if stop(): return
    if not extend:
        g=max(best,key=lambda g:rank(points[best[g],g,WARM,old.FRONT,SEED,SHORT]))
        extend[g]=(old.MID,)
    for g,budgets in extend.items():
        for b in budgets:
            for m,sampler in ((best[g],old.FRONT),("grpo",old.FRONT),("grpo",old.UNIFORM)):
                point(m,g,WARM,sampler,SEED,b)
                if stop(): return
    peak=max((r for r in points.values() if r["origin"]==WARM),key=rank)
    if peak["dev"]>34:
        g,m,s=peak["group"],peak["method"],peak["sampler"]
        control=old.UNIFORM if (m,s)==("grpo",old.FRONT) else old.FRONT
        for b in (SHORT,old.MID,old.LONG):
            for method,sampler in ((m,s),("grpo",control)):
                point(method,g,WARM,sampler,SEED+1,b)
                if stop(): return
            if b==peak["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=list(points.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    else: main()
