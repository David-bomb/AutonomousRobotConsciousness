"""Подготовка по 2048 обновлений во всех парах. Отдельно меняем seed только онлайн и обоих этапов."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

from early_family39 import LEADER
import elite_budget_checkpoint as prep
from frontier_data import FOLDER
import iterated_native as base
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course,digest,read
import service_leaf_training as old
from verify_series import evaluate

OUT=HERE/"leaf-replication"
WINNER=HERE/"runs/grpo-g4-leaves-4-s95002-elite-transfer/1024"
PAIRS=((SEED,SEED),(SEED,SEED+1),(SEED+1,SEED+1),(SEED+2,SEED+2))
GROUPS=(0,4)
STEP=2048
BUDGET=1024


def source(seed,n):
    folder=old.OUT if seed==SEED else OUT/f"prep-{seed}"
    return folder/f"n{n}/models/warm"/str(STEP)


def original(seed):
    return HERE/f"runs/grpo-g4-leaves-4-s{seed}-elite-transfer"/str(BUDGET)


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",pairs=PAIRS,arms=GROUPS,donor=digest(LEADER/"weights.pt"),
        code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","iterated_native.py","service_leaf_training.py",
                 "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        source=digest(old.OUT/"registration.json"),complete=digest(old.OUT/"complete.json"),
        matched_initial={str(n):digest(source(SEED,n)/"weights.pt") for n in GROUPS},check=digest(old.OUT/"check.json"),
        primary=digest(WINNER/"dev-native-cpu-replay.json"),bank=digest(base.OUT/"data.json"),train=digest(FOLDER/"train.json"),
        held=digest(FOLDER/"probe.json"),step=STEP,lr=.0001,T=.25,G=4,starts=16,budget=BUDGET,online_lr=.000025,epochs=2,
        design="Replicate 41 on the exact equal preparatory budget, retaining the registered four departures recipe and its matched zero control. First contrast the old 2048-step models for two online seeds (reuse measured treatments). Then repeat both preparation and fresh GRPO with new seeds 95003 and 95004. Use identical amount-independent RNG states in both arms of each pair. The initial weights before preparation remain first 39 in every pair. Report dev and stage at the original 1024-command online threshold for every pair. Stop at confirmed online dev>=50.")
    course.register(OUT/"registration.json",spec)


def check():
    assert read(WINNER/"dev-native-cpu-replay.json")["all_records_equal"] and read(WINNER/"summary.json")["dev"]==41
    assert read(old.OUT/"registration.json")["weights"]==digest(LEADER/"weights.pt")
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for n in GROUPS:
        path=source(SEED,n)
        s=read(path/"summary.json")
        assert s["step"]==STEP and evaluate(path,s,ids,stages)==digest(path/"weights.pt")
    scores=[]
    for seed in (SEED,SEED+1):
        p=original(seed)
        s=read(p/"summary.json")
        assert evaluate(p,s,ids,stages)==digest(p/"weights.pt")
        assert s["config"]["source_weights"]==digest(source(SEED,4)/"weights.pt")
        assert s["config"]["seed"]==seed and s["config"]["budget"]==BUDGET
        scores.append(s["dev"])
    raw,arms,bounds,_,ids=base.load()
    leaves,stats=old.examples(raw,bounds,ids)
    assert stats==read(old.OUT/"check.json")["stats"]
    for seed in (SEED+1,SEED+2):
        rng=[np.random.default_rng(seed) for n in GROUPS]
        for _ in range(500):
            a,b=[old.draw(g,arms["expanded"],bounds,leaves,n) for g,n in zip(rng,GROUPS)]
            assert np.array_equal(a[:92],b[:92]) and np.isin(b[-4:],leaves).all()
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),known=scores,steps=STEP,pairs=96000))
    print(read(OUT/"check.json"),flush=True)


def prepare(seed):
    raw,arms,bounds,_,ids=base.load()
    leaves,stats=old.examples(raw,bounds,ids)
    assert stats==read(old.OUT/"check.json")["stats"]
    teacher=old.policy(LEADER/"weights.pt","cuda")
    data=dict(raw,action=np.arange(int(bounds[len(ids)*8]),dtype=np.int64))
    held=read(FOLDER/"probe.json")
    def objective(q,positions,w):
        idx=positions.detach().cpu().numpy()
        with torch.no_grad():
            t=(teacher(*old.inputs(raw,idx[:80],"cuda"))/.25).softmax(1)
            a=torch.as_tensor(raw["action"][idx],device=q.device,dtype=torch.long)
        return old.loss(q,t,a,w)
    for n in GROUPS:
        dest=source(seed,n).parents[2]
        assert dest==OUT/f"prep-{seed}"/f"n{n}"
        course.register(dest/"registration.json",dict(seed=seed,n=n,common=digest(OUT/"registration.json")))
        def sample(rng,opts,bounds):
            return old.draw(rng,opts,bounds,leaves,n)
        with patch.object(prep,"OUT",dest),patch.object(prep,"SEED",seed),patch.object(prep,"PARENT",LEADER),patch.object(prep,"draw",sample),patch.object(prep,"objective",objective):
            p=prep.train("warm",STEP,data,arms["expanded"],bounds,held)
        assert p["weights"]==digest(source(seed,n)/"weights.pt")


def main():
    if old.TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"decision-student/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    result=[]
    for init,online in PAIRS:
        if init!=SEED:prepare(init)
        points=[]
        for n in GROUPS:
            parent=source(init,n)
            arm="leaves-4" if init==SEED and n==4 else f"leaves-match{init}-{n}"
            if init!=SEED or n!=4:
                transfer(arm,parent,[BUDGET],online)
                if old.TARGET.exists():return
            path=HERE/f"runs/grpo-g4-{arm}-s{online}-elite-transfer"/str(BUDGET)
            p=read(path/"summary.json")
            assert p["config"]["source_weights"]==digest(parent/"weights.pt")
            points.append(dict(arm=arm,n=n,prep=read(parent/"summary.json")["dev"],**{k:p[k] for k in ("dev","stage","commands","updates","weights")}))
        result.append(dict(init=init,online=online,rows=points,delta=points[1]["dev"]-points[0]["dev"]))
        course.register(OUT/f"pair-{init}-{online}.json",result[-1])
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),results=result))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: main()
    else: raise SystemExit("Use --check or no arguments")
