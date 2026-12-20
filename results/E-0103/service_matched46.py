"""Парный повтор LLDS фазы 126 с одинаковым размером пакета у двух частей штрафа."""
import json
import llds_batched
import service_temperature46 as ref
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED, METHODS,course,digest,read
import measure,night
import leader_family as base
import service_family41 as paired
from service_plane46 import PARENTS as SOURCES
import service_window_training as window
from service_wall45_transfer import ARMS as COLS
from service_leaf_training import TARGET
from verify_series import evaluate

from service_entry46 import SOURCE as LEADER

OUT=HERE/"matched46"
TEMPS={"cold":.10,"control":.25,"hot":.40}
PARENTS={k:LEADER for k in TEMPS}
COLUMNS=list(range(512,544))
ARMS=tuple(PARENTS)
GROUPS=(4,16,32)
LOSSES=("llds",)
STEPS=(1024,4096,16384)

def spec():
    ctrl=ref.spec()
    record=read(ref.OUT/"registration.json")
    assert read(ref.OUT/"check.json")["registration"]==digest(ref.OUT/"registration.json")
    assert all(record[k]==ctrl[k] for k in ("driver","lr","temperatures","weights","code"))
    return dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=ctrl["weights"],source=ctrl["source"],
        reference=digest(ref.OUT/"registration.json"),proof=digest(HERE/"llds46-probe-v2/result.json"),
        calibrated=digest(HERE/"llds_batched.py"),code=ctrl["code"],inputs=ctrl["input_code"],
        arms=ARMS,columns=COLUMNS,methods=LOSSES,temperatures=TEMPS,groups=GROUPS,budgets=STEPS,lr=.000025,epochs=2,
        native=ctrl["native"],frontier=ctrl["frontier"],achieved=ctrl["achieved"],pools=ctrl["pools"],
        design="Repeat only LLDS from phase 126. Same donor, seed, curriculum, G, sampled old log probabilities for PPO ratio, learning rate, gradient clipping, normalization, A>=0 and coefficient .2. Only compute hinge difference using a frozen copy of sampling policy in identical minibatch order and size, keeping the real sampling probability for the primary ratio. Require first-group records identical in each pair. A fresh Adam on a zero-reward single group must leave all parameters unchanged. Report outcomes and actual command counts paired with immutable original runs. Repeat best per G at all temperatures on seed+1 if >46, stop when online target >=50 verified.")

def check():
    torch.set_num_threads(1)
    cfg=spec()
    assert COLUMNS==ref.COLUMNS and TEMPS==ref.TEMPS and GROUPS==ref.GROUPS and STEPS==ref.STEPS and LEADER==ref.LEADER
    probe=read(HERE/"llds46-probe-v2/result.json")
    assert probe["registration"]==digest(HERE/"llds46-probe-v2/registration.json")
    assert all(probe["groups"][t]["raw_grad_max"]>0 for t in TEMPS)
    assert all(u["matched_grad"]==0 for t in TEMPS for u in probe["groups"][t]["stats"])
    proof=llds_batched.check()
    course.register(OUT/"registration.json",cfg)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=proof,paired_gpu=cfg["proof"]))
    print(read(OUT/"check.json"),flush=True)

def point(arm,sets,rows,m,g,b,seed,trial):
    SOURCE=PARENTS[arm]
    origin="matched46-"+arm
    init=measure.initialize
    def initialize(name,selected):
        learner=init(name,selected)
        assert not learner.optim.state and all(group["weight_decay"]==0 for group in learner.optim.param_groups)
        window.limit(learner.net)
        return learner
    run=night.run
    def calibrated(cfg,*args):
        assert cfg["origin"]==origin and "temperature" not in cfg
        cfg["temperature"]=TEMPS[arm]
        return run(cfg,*args)
    with patch.object(night,"fit",llds_batched.fit),patch.object(window,"COLUMNS",COLUMNS),patch.object(measure,"initialize",initialize),patch.object(night,"run",calibrated):
        p=paired.point(origin,SOURCE,base.NativeFamilySchedule,trial,sets,rows,m,g,b,seed)
        path=HERE/"runs"/f"{m}-g{g}-{origin}-s{seed}-{base.FRONT}"/str(b)
        p["changed"]=window.diff(window.state(SOURCE),window.state(path))
    assert read(path/"summary.json")["config"]["temperature"]==TEMPS[arm]
    p.update(arm=arm,temperature=TEMPS[arm])
    if seed==SEED:
        prev=read(ref.OUT/"points"/f"{arm}-{m}-g{g}-{seed}-{b}.json")
        before=HERE/"runs"/f"{m}-g{g}-temperature46-{arm}-s{seed}-{base.FRONT}"
        first=json.loads((path.parent/"groups.jsonl").read_bytes().splitlines()[0])
        prior=json.loads((before/"groups.jsonl").read_bytes().splitlines()[0])
        assert first["rides"]==prior["rides"] and first["task"]==prior["task"]
        if first["wins"]==0:
            assert first["max_grad"]==first["mean_loss"]==0
            if p["groups"]==1:assert p["changed"]==0
        p.update(paired_dev=prev["dev"],paired_changed=prev["changed"],paired_commands=prev["commands"],
                 previous_gradient=prior["max_grad"],first_gradient=first["max_grad"],first_equal=True)
    course.register(OUT/"points"/f"{arm}-{m}-g{g}-{seed}-{b}.json",p)
    return p

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"transfer46/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    s=spec()
    course.register(OUT/"registration.json",s)
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    pools,rows=paired.pools_and_rows()
    records=[]
    def run(a,g,b,seed):
        p=point(a,pools,rows,"llds",g,b,seed,s["frontier"])
        records.append(p)
        return TARGET.exists()
    for b in STEPS:
        for g in GROUPS:
            for a in ARMS:
                if run(a,g,b,SEED):return
    selected={}
    for g in GROUPS:
        best=max((q for q in records if q["group"]==g and q["seed"]==SEED),key=paired.rank)
        selected[str(g)]=best
        if best["dev"]>46:
            for b in STEPS:
                for a in ARMS:
                    if run(a,g,b,SEED+1):return
                if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),selected=selected,outcomes=records))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
