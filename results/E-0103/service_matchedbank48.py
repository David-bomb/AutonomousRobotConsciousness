"""Сравнить методы на одинаковом числе исходных задач. Число действий определяет среда."""
from pathlib import Path
import sys
import json
from unittest.mock import patch
import torch

from protocol import HERE,digest,read,SEED,course,METHODS
import night
import measure
import llds_batched
from service_closefamily48 import Lesson,OUT as BASE,SOURCE,G,COLS,T,FOLDER
from service_window_training import state,TARGET
import service_window_training as window
from service_by_groups48 import run_locked
from family_report import publish

OUT=HERE/"matchedbank48"
PREVIOUS="consensus48"
LESSON="all"
COUNTS=(8,16)

def plan(seed):
    schedule=Lesson(None,seed)
    schedule.begin_block(dict(lesson=LESSON))
    return [list(schedule.next())for _ in range(max(COUNTS))]

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),selection=digest(BASE/"selection.json"),
        precedence=digest(BASE/"registration.json"),train=digest(FOLDER/"train.json"),orders=digest(OUT/"orders.json"),
        code={f:digest(HERE/f)for f in ("service_by_groups48.py","service_closefamily48.py","service_window_training.py","night.py","objectives.py","llds_batched.py","family_report.py")},
        lesson=LESSON,params=COLS,methods=METHODS,temperature=T,groups=G,starts=1,group_budget=COUNTS,lr=.000025,epochs=2,
        design="Same real starts, sampling temperature, weights, six losses and 20 service columns as the 91-parent all lesson of 165. Compare G=4,16,32 after exactly 8 and 16 full groups in identical order. Each group counts even when DAPO discards it. Store realized commands as budget and planned_groups as experimental cutoff. Compare with the first 2048-command trajectory prefixes from phase 165. Cost in commands is not matched. Repeat best vs GRPO with the same G on the second seed if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def reference(m,g):
    return HERE/"runs"/f"{m}-g{g}-serviceclose48-all-s{SEED}-serviceclose48"

def check():
    torch.set_num_threads(1)
    reg=read(BASE/"registration.json")
    assert reg["selection"]==digest(BASE/"selection.json") and reg["train"]==digest(FOLDER/"train.json")
    assert reg["weights"]==digest(SOURCE/"weights.pt")==read(SOURCE/"dev-native-cpu-replay.json")["weights"]
    assert reg["temperature"]==T==.1 and reg["params"]==COLS and reg["methods"]==list(METHODS)
    assert reg["code"]["night.py"]==digest(HERE/"night.py") and reg["code"]["llds_batched.py"]==digest(HERE/"llds_batched.py")
    assert all(llds_batched.check().values())
    bank={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    selection=read(BASE/"selection.json")
    orders={str(s):plan(s)for s in (SEED,SEED+1)}
    for seed,seq in orders.items():
        assert len({k for k,g in seq})==len(seq) and all(t in selection[k]and "train" in bank[t]["name"]for t,k in seq)
        assert [k for t,k in seq]==[LESSON,"won"]*(max(COUNTS)//2)
    course.register(OUT/"orders.json",orders)
    paired={}
    for g in G:
        for m in METHODS:
            parent=reference(m,g)
            s=read(parent/"2048/summary.json")
            cfg=s["config"]
            assert cfg["method"]==m and cfg["lesson"]==LESSON and cfg["group"]==g and cfg["temperature"]==T and cfg["starts_per_batch"]==1
            n=s["groups"]
            assert 0<n<=min(COUNTS)
            tape=[json.loads(line)for line in (parent/"groups.jsonl").read_bytes().splitlines()[:n]]
            assert [[p["task"],p["kind"]]for p in tape]==orders[str(SEED)][:n]
            assert tape[-1]["commands"]==s["commands"]>=2048
            paired[parent.name]=dict(groups=n,commands=s["commands"],receipt=digest(parent/"2048/summary.json"))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),reference=paired,order_verified=True))
    print(len(paired),sorted(set(p["groups"]for p in paired.values())),flush=True)

def point(m,g,cap,seed,bank,rows):
    tag=f"matchedbank48-{LESSON}"
    initial=measure.initialize
    def initialize(name,selected):
        assert name==tag and seed==selected
        learner=initial("grpo",selected)
        learner.net.load_state_dict(torch.load(SOURCE/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for opt in learner.optim.param_groups:
            assert opt["weight_decay"]==0
            opt["lr"]=.000025
        window.limit(learner.net)
        return learner
    cfg=dict(method=m,group=g,origin=tag,course=OUT.name,seed=seed,planned_groups=cap,lesson=LESSON,temperature=T,starts_per_batch=1,
             learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),selection=digest(BASE/"selection.json"),
             source_weights=digest(SOURCE/"weights.pt"),group_plan=digest(OUT/"registration.json"))
    with patch.object(window,"COLUMNS",COLS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"run_locked",run_locked):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(s["commands"])
        changed=window.diff(state(SOURCE),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    assert s["groups"]==cap and s["config"]==dict(cfg,budget=s["commands"])
    tape=[json.loads(line)for line in (path.parent/"groups.jsonl").read_bytes().splitlines()[:cap]]
    assert [[p["task"],p["kind"]]for p in tape]==read(OUT/"orders.json")[str(seed)][:cap]
    prefix={}
    if seed==SEED:
        ref=reference(m,g)
        n=read(ref/"2048/summary.json")["groups"]
        old=[json.loads(line)for line in (ref/"groups.jsonl").read_bytes().splitlines()[:n]]
        assert n<=cap and old[0]["rides"]==tape[0]["rides"]
        prefix=dict(n=n,same_rides=sum(a["rides"]==b["rides"]for a,b in zip(old,tape[:n],strict=True)),
                    same_updates=sum(a["updates"]==b["updates"]for a,b in zip(old,tape[:n],strict=True)))
    if s["dev"]>=50:night.verify_candidate(s["config"],s)
    publish()
    return dict(origin=tag,method=m,group=g,lesson=LESSON,seed=seed,budget=s["commands"],planned_groups=cap,changed=changed,
                prefix=prefix,**{k:s[k]for k in ("dev","stage","commands","updates","weights")})

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    bank=read(FOLDER/"train.json")
    rows={r["task_id"]:r for r in bank["native"]}
    results=[]
    repeat=[]
    for cap in COUNTS:
        for g in G:
            for m in METHODS:
                results.append(point(m,g,cap,SEED,bank,rows))
                if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>48:
        for cap in COUNTS:
            for m in dict.fromkeys(("grpo",best["method"])):
                repeat.append(point(m,best["group"],cap,SEED+1,bank,rows))
                if TARGET.exists():return
            if cap==best["planned_groups"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
