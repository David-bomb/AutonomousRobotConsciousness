"""Температура и шаг обновления на 11 ранее найденных учебных циклах."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch

from protocol import HERE, course, digest, read, SEED
from service_cyclelesson48 import OUT as TRIAL, ALG, G, SEEDS, COLS, COUNTS, FOLDER, Lesson, SOURCE, prepare
from service_post176 import PARENTS, source, TRIAL as FRESH
from service_by_groups48 import run_locked
from service_window_training import state, TARGET
import service_window_training as window
from family_report import publish
import night
import measure

OUT = HERE/"cycletemp49"
PREVIOUS = "credit100post"
ACTORS = {"ref":SOURCE, "new":PARENTS["eachnativefull"]}
TEMP = (.1,.05)
LR = (.000025,.0001)
CASES = [(k,t,lr) for k in ("new","ref") for t in TEMP for lr in LR
         if not (k=="ref" and t==.1 and lr==.000025)]


def register():
    spec = dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,seeds=SEEDS,
        weights={k:digest(f/"weights.pt")for k,f in ACTORS.items()},cases=CASES,
        source=digest(TRIAL/"complete.json"),train=digest(FOLDER/"train.json"),selection=digest(TRIAL/"selection.json"),
        orders=digest(TRIAL/"orders.json"),fresh=digest(FRESH/"result.json"),diagnostic=digest(HERE/"service-followup/logits-179.json"),
        code={f:digest(HERE/f)for f in ("service_cyclelesson48.py","service_cycle48.py","service_post176.py","service_post49.py",
            "service_by_groups48.py","service_window_training.py","night.py","objectives.py","llds_batched.py","family_report.py")},
        methods=ALG,params=COLS,temperature=TEMP,groups=[G],starts=1,group_budget=COUNTS,lr=LR,epochs=2,
        design="Only the within-cycle order of 179. Factorial T and Adam step on 144 and 176 separately. "
        "Reuse original matched 144 results at T=.1 and lr=.000025 instead of counting duplicates. "
        "Label miss always means failure of 144. The 176 policy already solved four of those 11. "
        "Compare after one or three passes. Equal groups do not imply equal commands or optimizer updates. "
        "No changes to evaluation. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def check():
    torch.set_num_threads(1)
    original = read(TRIAL/"complete.json")
    assert original["registration"]==digest(TRIAL/"registration.json")
    assert read(TRIAL/"registration.json")["orders"]==digest(TRIAL/"orders.json")
    assert read(TRIAL/"registration.json")["train"]==digest(FOLDER/"train.json")
    assert read(TRIAL/"registration.json")["weights"]==digest(SOURCE/"weights.pt")
    reference = [p for p in original["outcomes"]+original["repeat"] if p["lesson"]=="within"]
    assert {(p["method"],p["seed"],p["planned_groups"]) for p in reference}=={(m,s,n)for m in ALG for s in SEEDS for n in COUNTS}
    assert len(reference)==8 and len(CASES)==7 and len(COLS)==20
    matched = {}
    for p in reference:
        folder = HERE/"runs"/f'{p["method"]}-g4-{p["origin"]}-s{p["seed"]}-{TRIAL.name}'/str(p["commands"])
        cfg = read(folder/"summary.json")["config"]
        assert p["weights"]==digest(folder/"weights.pt") and cfg["temperature"]==.10 and cfg["learning_rate"]==.000025
        assert cfg["group"]==4 and cfg["starts_per_batch"]==1
        matched[folder.relative_to(HERE).as_posix()] = digest(folder/"summary.json")
    won,within,_,_ = prepare()
    hard = {x["task_id"] for x in within}
    rows,tapes = source("eachnativefull")
    new = {row["task_id"] for row,t in zip(rows,tapes,strict=True) if t["success"]}
    assert len(hard)==11 and len(new)==389 and len(new & hard)==4
    for seed in SEEDS:
        lesson = Lesson(None,seed)
        lesson.begin_block(dict(lesson="within"))
        draws = [lesson.next() for _ in range(max(COUNTS))]
        assert draws==read(TRIAL/"orders.json")[str(seed)]["within"]
        for pos in (0,22,44):
            assert {k for k,t in draws[pos:pos+22] if t=="miss"}==hard
        wins = {k for k,t in draws if t=="won"}
        assert len(wins)==33 and wins<=new and wins<=set(won["won"])
    for key,path in ACTORS.items():
        rec = read(path/"dev-native-cpu-replay.json")
        assert rec["dev"]==(48 if key=="ref"else 49) and rec["weights"]==digest(path/"weights.pt") and rec["all_records_equal"]
    # The sampler and both losses divide scores by .25. Verify the common hook and its removal.
    identity = torch.nn.Identity()
    z = torch.linspace(-1,1,80,dtype=torch.float64).reshape(10,8)
    for t in TEMP:
        hook = night.training_temperature(identity,t)
        assert torch.allclose(identity(z)/.25,z/t,atol=1.e-12,rtol=0.)
        hook.remove()
        assert torch.equal(identity(z),z)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),matched=matched,
        starts=len(hard),common_successes_per_seed=33,already_won_new=len(new&hard),
        grids=len(CASES),branches=len(CASES)*len(ALG)*len(SEEDS),temperatures=TEMP))
    print("verified",len(matched),"historical controls,",len(CASES)*len(ALG)*len(SEEDS),"branches")


def point(m,key,temp,lr,cap,seed,bank,rows):
    tag = f"cycletemp49-{key}-t{round(temp*1000)}-a{round(lr*1000000)}"
    actor = ACTORS[key]
    initial = measure.initialize
    def initialize(name,selected):
        assert name==tag and seed==selected
        learner = initial("grpo",selected)
        learner.net.load_state_dict(torch.load(actor/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for opt in learner.optim.param_groups:
            assert opt["weight_decay"]==0
            opt["lr"]=lr
        window.limit(learner.net)
        return learner
    cfg = dict(method=m,group=G,origin=tag,course=OUT.name,parent=key,seed=seed,planned_groups=cap,lesson="within",temperature=temp,
        starts_per_batch=1,learning_rate=lr,family_bank=digest(FOLDER/"train.json"),selection=digest(TRIAL/"selection.json"),
        source_weights=digest(actor/"weights.pt"),group_plan=digest(OUT/"registration.json"))
    with patch.object(window,"COLUMNS",COLS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"run_locked",run_locked):
        s = night.run(cfg,bank,rows,Lesson)
        path = HERE/"runs"/night.key(cfg)/str(s["commands"])
        changed = window.diff(state(actor),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(actor/"dev/rides.json")
    assert s["groups"]==cap and s["config"]==dict(cfg,budget=s["commands"])
    tape = [json.loads(line)for line in (path.parent/"groups.jsonl").read_bytes().splitlines()[:cap]]
    assert [[p["task"],p["kind"]]for p in tape]==read(TRIAL/"orders.json")[str(seed)]["within"][:cap]
    if s["dev"]>=50:
        night.verify_candidate(s["config"],s)
    publish()
    return dict(origin=tag,parent=key,method=m,group=G,lesson="within",temp=temp,lr=lr,seed=seed,budget=s["commands"],
        planned_groups=cap,changed=changed,**{k:s[k]for k in ("dev","stage","commands","updates","weights")})


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    bank = read(FOLDER/"train.json")
    rows = {r["task_id"]:r for r in bank["native"]}
    results,repeat = [],[]
    for seed,record in zip(SEEDS,(results,repeat),strict=True):
        for cap in COUNTS:
            for m in ALG:
                for key,temp,lr in CASES:
                    record.append(point(m,key,temp,lr,cap,seed,bank,rows))
                    if TARGET.exists():return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
