"""Парные курсы для малых и больших объездов при одинаковых уровнях длины пути."""
from collections import Counter
import json
from pathlib import Path
import pickle
import random
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,read,digest,SEED
from frontier_data import FOLDER
from service_short_reference import ACTORS,MODES,SHORT,BASE,TYPES,decks,pack,evaluate,OUT as REFERENCE
from service_window_training import state,TARGET
from service_skillshift48 import ONLINE_COLS
import service_countpool49 as batch
import service_window_training as window
import family_report
import measure
import night

OUT=HERE/"shortcourse49"
PREVIOUS="axisstart49"
SEEDS=(SEED,SEED+1)
COUNTS=(32,128)
G=4
T=.25
LR=.000025
COLUMNS=ONLINE_COLS
WIDTH=16


def training():
    native=read(FOLDER/"train.json")["native"]
    pool=decks("train")
    bank={"native":native,**{m:pack(b) for m,b in pool.items()}}
    rows={t["task_id"]:t for group in bank.values() for t in group}
    assert [len(bank[m])for m in ("native","short","long")]==[960,500,500]
    assert len(rows)==len({r["geometry"] for r in rows.values()})==1960
    assert all("train" in t["name"] and t["feasible_length"] is not None for t in rows.values())
    return bank,rows


def plans(bank):
    orders={}
    for seed in SEEDS:
        rng=random.Random(f"E103-shortcourse/{seed}")
        native=rng.sample(bank["native"],48)
        indices=[[i for i,v in enumerate(bank["long"])if v["group"]==g and v["band"]==level]
                 for g in range(5) for level in (3,4)]
        assert all(len(seq)==50 for seq in indices)
        for seq in indices:rng.shuffle(seq)
        sequences={m:[] for m in MODES}
        for step in range(8):
            group=[(k[step],"service")for k in indices]+[(step*6+j,"native")for j in range(6)]
            rng.shuffle(group)
            for i,typ in group:
                for m in MODES:
                    val=native[i] if typ=="native" else bank[m][i]
                    sequences[m].append([val["task_id"],"native" if typ=="native" else TYPES[val["group"]]])
        orders[str(seed)]=sequences
    return orders


class Lesson:
    def __init__(self,pool,seed):
        self.seed=seed
        self.weak=set()
        self.n=0
        self.seq=None
    def begin_block(self,cfg):
        seq=read(OUT/"orders.json")[str(self.seed)][cfg["lesson"]]
        assert self.seq is None or self.seq==seq
        self.seq=seq
    def next(self):
        pair=self.seq[self.n]
        self.n+=1
        return pair


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,seeds=SEEDS,methods=["grpo"],
        weights={k:digest(f/"weights.pt")for k,f in ACTORS.items()},short_checks=digest(SHORT/"checks.json"),
        baseline=digest(REFERENCE/"result.json"),train=digest(FOLDER/"train.json"),orders=digest(OUT/"orders.json"),
        banks={m:digest(f/"train.json")for m,f in (("short",SHORT),("long",BASE))},
        validation={m:digest(f/"validation.json")for m,f in (("short",SHORT),("long",BASE))},
        code={f:digest(HERE/f)for f in ("service_shortdetours.py","service_shortdetours_v2.py","service_short_reference.py",
            "service_countpool49.py","service_wakeonline48.py","service_window_training.py","service_skillshift48.py",
            "night.py","objectives.py","pooled_groups.py","family_report.py","measure.py")},
        columns=COLUMNS,temperature=T,groups=[G],starts=WIDTH,group_budget=COUNTS,lr=LR,epochs=2,
        design="Two actors: phase 176 GRPO leader, phase 205 all4 before GRPO. Compare original large detours with "
        "new small ones on the same pair of length bands. Every 16 consecutive starts are 6 identical native train "
        "tasks plus one of each type per band. Matched by required services and order, direction, side, spur subtype, "
        "position in schedule and step count. Different maps. No validation in fitting. Group width 4, two updates "
        "per group pooled over 16 starts, variable command cost. Use unchanged 100 dev and 100 stage plus both "
        "additional panels of 100 recorded separately. Two seeds. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def validate_orders(bank,rows,orders):
    assert set(orders)==set(map(str,SEEDS))
    val=decks("validation")
    for field in ("task_id","geometry","name"):
        a={r[field]for r in rows.values()}
        b={v[field]for m in val.values() for v in pack(m)}
        assert len(b)==200 and not a&b
    for seed in SEEDS:
        pair=orders[str(seed)]
        for m in MODES:
            seq=pair[m]
            assert len(seq)==128 and len({k for k,_ in seq})==128
            lesson=Lesson(bank,seed)
            lesson.begin_block(dict(lesson=m))
            for i in range(0,128,16):
                if i==32:
                    lesson=pickle.loads(pickle.dumps(lesson))
                    lesson.begin_block(dict(lesson=m))
                batch0=[lesson.next()for _ in range(16)]
                assert batch0==seq[i:i+16]
                assert Counter(kind for _,kind in batch0)=={"native":6,**{k:2 for k in TYPES}}
                assert {(rows[k]["band"],kind)for k,kind in batch0 if kind!="native"}=={(l,k)for l in (3,4)for k in TYPES}
        for (u,g),(v,h) in zip(pair["long"],pair["short"],strict=True):
            assert g==h
            if g=="native":
                assert u==v
                continue
            assert u!=v and rows[u]["name"].startswith("svc1-train-") and rows[v]["name"].startswith("svc2-train-")
            for key in ("band","index","required","first_site","topology","heading","side","group"):
                assert rows[u][key]==rows[v][key]


def audit(path,bank):
    # Extend the lookup for the original tape checker only on this one run.
    config=read(path/"summary.json")["config"]
    reg=read(OUT/"registration.json")
    assert config["group_plan"]==digest(OUT/"registration.json") and config["supplements"]==reg["banks"]
    prior=family_report.read
    def include_train(file):
        data=prior(file)
        if file==HERE/"train-pools.json":
            return {**data,**{"pair-"+m:bank[m] for m in MODES}}
        return data
    with patch.object(family_report,"read",include_train):
        result=family_report.audit(path)
    assert result["distinct_tasks"]==result["distinct_geometries"]==config["planned_groups"]
    return result


def check():
    torch.set_num_threads(1)
    bank,rows=training()
    p=plans(bank)
    course.register(OUT/"orders.json",p)
    validate_orders(bank,rows,p)
    assert p==plans(bank) and batch.WIDTH==WIDTH==16 and len(COLUMNS)==20
    assert G==4 and all(c%WIDTH==0 for c in COUNTS)
    base=read(REFERENCE/"result.json")
    assert base["registration"]==digest(REFERENCE/"registration.json")
    for k,f in ACTORS.items():
        assert read(REFERENCE/"registration.json")["actors"][k]==digest(f/"weights.pt")
        assert read(f/"summary.json")["dev"]==(49 if k=="winner" else 40)
        for split,n in (("train",500),("validation",100)):
            for mode in MODES:
                v=base["results"][k][split][mode]
                assert v["file"]==digest(REFERENCE/k/split/mode/"result.json") and v["counts"]["maps"]==n
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),train=len(rows),
        native_per_block=6,added_per_block=10,paired_per_seed=80,seeds=SEEDS,groups=COUNTS,aligned=True))
    print("verified",len(rows),"train, 2 matched curricula and 2 seeds")


def point(key,mode,cap,seed,bank,rows):
    tag=f"{OUT.name}-{key}-{mode}"
    actor=ACTORS[key]
    initial=measure.initialize
    def initialize(name,selected):
        assert name==tag and seed==selected
        learner=initial("grpo",selected)
        learner.net.load_state_dict(torch.load(actor/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for opt in learner.optim.param_groups:
            assert opt["weight_decay"]==0
            opt["lr"]=LR
        window.limit(learner.net)
        return learner
    reg=digest(OUT/"registration.json")
    cfg=dict(method="grpo",group=G,origin=tag,course=OUT.name,parent=key,seed=seed,planned_groups=cap,lesson=mode,
        temperature=T,starts_per_batch=WIDTH,learning_rate=LR,family_bank=digest(FOLDER/"train.json"),
        selection=digest(OUT/"orders.json"),source_weights=digest(actor/"weights.pt"),group_plan=reg,
        supplements=read(OUT/"registration.json")["banks"])
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"run_locked",batch.run_locked):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(s["commands"])
        changed=window.diff(state(actor),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(actor/"dev/rides.json")
    assert s["groups"]==cap and s["updates"]==2*cap and s["config"]==dict(cfg,budget=s["commands"])
    tape=[json.loads(line)for line in (path.parent/"groups.jsonl").read_bytes().splitlines()[:cap]]
    assert [[v["task"],v["kind"]]for v in tape]==read(OUT/"orders.json")[str(seed)][mode][:cap]
    for v in tape:
        row=rows[v["task"]]
        assert all(t["name"]==row["name"] and t["geometry"]==row["geometry"]for t in v["rides"])
    if s["dev"]>=50:
        night.verify_candidate(s["config"],s)
    audit(path,bank)
    family_report.publish()
    if TARGET.exists():return None
    with torch.inference_mode():
        service=evaluate(path/"weights.pt",OUT/"validation"/f"{tag}-{seed}"/str(cap),decks("validation"),reg)
    return dict(origin=tag,parent=key,method="grpo",group=G,lesson=mode,seed=seed,budget=s["commands"],
        planned_groups=cap,changed=changed,service=service,**{k:s[k]for k in ("dev","stage","commands","updates","weights")})


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    bank,rows=training()
    validate_orders(bank,rows,read(OUT/"orders.json"))
    results,repeat=[],[]
    for seed,record in zip(SEEDS,(results,repeat),strict=True):
        for cap in COUNTS:
            for key in ACTORS:
                for mode in MODES:
                    record.append(point(key,mode,cap,seed,bank,rows))
                    if TARGET.exists():return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
