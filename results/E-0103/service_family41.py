"""Сопоставление шести методов на едином курсе из подтверждённых весов 41."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch

from family_report import publish
import leader_family as base
import measure
import night
from protocol import HERE, SEED, METHODS, course, digest, read
from service_leaf_replication import WINNER
from service_leaf_training import TARGET
from verify_series import evaluate

OUT=HERE/"family41"
GROUPS=(4,16,32)
STEPS=(1024,4096,16384)
ORIGIN="leaves41-old"


def spec():
    return dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(WINNER/"weights.pt"),
                native=digest(base.FOLDER/"train.json"),achieved=digest(base.MAPS/"train.json"),
                frontier=digest(base.OUT/"calibration-result.json"),pools=digest(HERE/"train-pools.json"),
                code={f:digest(HERE/f) for f in ("leader_family.py","early_family39.py","protocol.py","measure.py","night.py","objectives.py")},
                reference=digest(HERE/"early-family39/registration.json"),check=digest(HERE/"objective-check.json"),
                methods=METHODS,groups=GROUPS,budgets=STEPS,lr=.000025,epochs=2,temperature=.25,
                design="Same native frontier as early-family39, one start at a time, fixed donor 41, fresh Adam per method and G. At each budget cover registered GRPO, LLDS, SAPO, GSPO, DCPO and DAPO. Rank by dev, stage, lower bump fraction, earlier budget. Within each G if beating 41, repeat best and GRPO from the same donor with new seed through best threshold. If best is GRPO, repeat with best alternative. No truncation of physical groups. Stop at confirmed online dev>=50.")


def pools_and_rows():
    pools=read(HERE/"train-pools.json")
    pools.update(read(base.FOLDER/"train.json"))
    pools.update({"goal-"+k:v for k,v in read(base.MAPS/"train.json").items()})
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    return pools,rows


def check():
    s=spec()
    ref=read(HERE/"early-family39/registration.json")
    frozen=read(base.OUT/"training-registration.json")
    proof=read(HERE/"objective-check.json")
    assert s["check"]==frozen["main_check"] and s["frontier"]==ref["frontier"]
    assert s["code"]["objectives.py"]==proof["method_code"]==ref["losses"]
    assert proof["cuda_update"].startswith("cuda") and all(proof[k] for k in ("legacy_equal","dcpo_revisit","dapo_filter"))
    assert set(METHODS)==set(frozen["methods"]) and all(k in proof for k in METHODS)
    assert all(frozen[k]==s[k] for k in ("native","achieved","lr","temperature","epochs"))
    assert s["weights"]==read(WINNER/"dev-native-cpu-replay.json")["weights"]
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    assert evaluate(WINNER,read(WINNER/"summary.json"),ids,stages)==s["weights"]
    pools,rows=pools_and_rows()
    assert len(pools["native"])==960 and all("train" in x["name"] for x in rows.values())
    samples=[]
    for seed in (SEED,SEED+1):
        schedule=base.NativeFamilySchedule(pools,seed)
        schedule.begin_block(dict(course=base.FRONT))
        picks=[]
        for _ in range(9):
            tid,mode=schedule.next()
            assert tid in rows
            picks.append((tid,mode))
        assert [x[1] for x in picks[:4]]==["recoverable"]*4
        samples.append(picks)
    course.register(OUT/"registration.json",s)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),objective=s["check"],
        source=s["weights"],cuda_checked=proof["gpu"],first_tasks=samples))
    print("Verified",len(rows),METHODS,flush=True)


def rank(p):
    return p["dev"],p["stage"],-p["bumps"],-p["budget"]


def point(origin,donor,schedule,calibration,pools,rows,method,g,b,seed):
    old=measure.initialize
    def initialize(name,selected):
        assert name==origin and selected==seed
        learner=old("grpo",seed)
        learner.net.load_state_dict(torch.load(donor/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for group in learner.optim.param_groups:group["lr"]=.000025
        return learner
    cfg=dict(method=method,group=g,origin=origin,course=base.FRONT,seed=seed,budget=b,learning_rate=.000025,
        family_bank=digest(base.FOLDER/"train.json"),achieved_bank=digest(base.MAPS/"train.json"),frontier=calibration,
        source_weights=digest(donor/"weights.pt"))
    with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize):
        r=night.run(cfg,pools,rows,schedule)
    assert cfg==r["config"]
    reference=HERE/"baselines"/f"{origin}-{seed}"
    assert read(reference/"dev/rides.json")==read(donor/"dev/rides.json")
    path=HERE/"runs"/night.key(cfg)/str(b)
    if r["dev"]>=50:night.verify_candidate(cfg,r)
    publish()
    return dict(method=method,group=g,origin=origin,seed=seed,budget=b,receipt=digest(path/"summary.json"),
                 **{k:r[k] for k in ("dev","stage","bumps","weights","commands","updates","groups")})


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"diagonal-restricted/complete.json").exists() and torch.cuda.is_available()
    s=spec()
    course.register(OUT/"registration.json",s)
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    pools,rows=pools_and_rows()
    records=[]
    def run(m,g,b,seed):
        p=point(ORIGIN,WINNER,base.NativeFamilySchedule,s["frontier"],pools,rows,m,g,b,seed)
        records.append(p)
        course.register(OUT/"points"/f"{m}-g{g}-{seed}-{b}.json",p)
        return TARGET.exists()
    for b in STEPS:
        for g in GROUPS:
            for m in METHODS:
                if run(m,g,b,SEED):return
    selected={}
    for g in GROUPS:
        group=[q for q in records if q["group"]==g and q["seed"]==SEED]
        best=max(group,key=rank)
        alt=max((p for p in group if p["method"]!="grpo"),key=rank)
        selected[str(g)]=dict(best=best,alternative=alt)
        if best["dev"]>41:
            for b in STEPS:
                for m in ("grpo",alt["method"]):
                    if run(m,g,b,SEED+1):return
                if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),selected=selected,outcomes=records))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else:raise SystemExit("Use --check or no arguments")
