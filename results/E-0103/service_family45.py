"""Шесть функций потерь. Сравнить полный градиент и локальные признаки из одного GRPO 45."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED, METHODS,course,digest,read
import measure
import leader_family as base
import service_family41 as paired
from service_blend45 import PARENTS
import service_window_training as window
from service_wall45_transfer import ARMS as COLS
from service_leaf_training import TARGET
from verify_series import evaluate

OUT=HERE/"family45"
SOURCE=PARENTS["main"]
COLUMNS=COLS["wall"]+COLS["service"]+list(range(615,627))
ARMS=("full","local")
GROUPS=(4,16,32)
STEPS=(4096,16384)

def spec():
    control=paired.spec()
    return dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),source=SOURCE.relative_to(HERE).as_posix(),
                reference=digest(paired.OUT/"registration.json"),common=digest(HERE/"service_family41.py"),code=control["code"],
                input_code={f:digest(HERE/f) for f in ("service_blend45.py","service_wall45_transfer.py","service_window_training.py")},
                native=control["native"],achieved=control["achieved"],frontier=control["frontier"],pools=control["pools"],
                check=control["check"],arms=ARMS,columns=COLUMNS,methods=METHODS,groups=GROUPS,budgets=STEPS,lr=.000025,epochs=2,temperature=.25,
                design="Same fixed source 45 on native frontier as phase 89. All six registered objectives. Compare full gradient vs 38 input columns for walls, services in window and previous action/result. G4,16,32 complete rides, one start at a time, fresh Adam per method and G. At each budget cover both arms. Selection by dev/stage/lower bump fraction/earlier. Within each G if beating 45, repeat both arms for GRPO and best alternative from same source with next seed through best threshold. Stop at verified online dev>=50.")

def check():
    torch.set_num_threads(1)
    s=spec()
    ref=read(paired.OUT/"registration.json")
    assert s["common"]==ref["driver"]
    assert s["code"]==ref["code"] and s["check"]==ref["check"]
    assert all(s[k]==ref[k] for k in ("native","achieved","frontier","pools","lr","temperature","epochs"))
    proof=read(HERE/"objective-check.json")
    assert s["code"]["objectives.py"]==proof["method_code"] and proof["cuda_update"].startswith("cuda")
    assert all(proof[k] for k in METHODS) and list(METHODS)==ref["methods"]
    assert len(set(COLUMNS))==len(COLUMNS)==38
    assert s["weights"]==read(SOURCE/"dev-native-cpu-replay.json")["weights"]
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    assert evaluate(SOURCE,read(SOURCE/"summary.json"),ids,stages)==s["weights"]
    pools,rows=paired.pools_and_rows()
    assert len(pools["native"])==960 and all("train" in x["name"] for x in rows.values())
    for i,seed in enumerate((SEED,SEED+1)):
        plan=base.NativeFamilySchedule(pools,seed)
        plan.begin_block(dict(course=base.FRONT))
        assert [list(plan.next()) for _ in range(9)]==read(paired.OUT/"check.json")["first_tasks"][i]
    with patch.object(window,"COLUMNS",COLUMNS):
        net=window.limit(window.policy(SOURCE/"weights.pt","cpu"))
        opt=torch.optim.Adam(net.parameters(),lr=s["lr"])
        net.head[0].weight.sum().backward()
        opt.step()
        assert window.diff(window.state(SOURCE),net.state_dict())==128*38
    course.register(OUT/"registration.json",s)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),objective=s["check"],
        source=s["weights"],cuda_checked=proof["gpu"],first_tasks=digest(paired.OUT/"check.json"),changed=128*38))
    print(read(OUT/"check.json"),flush=True)

def point(arm,sets,rows,m,g,b,seed,trial):
    origin="family45-"+arm
    init=measure.initialize
    def initialize(name,selected):
        learner=init(name,selected)
        assert not learner.optim.state and all(group["weight_decay"]==0 for group in learner.optim.param_groups)
        if arm=="local":window.limit(learner.net)
        return learner
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(measure,"initialize",initialize):
        p=paired.point(origin,SOURCE,base.NativeFamilySchedule,trial,sets,rows,m,g,b,seed)
        path=HERE/"runs"/f"{m}-g{g}-{origin}-s{seed}-{base.FRONT}"/str(b)
        if arm=="local":p["changed"]=window.diff(window.state(SOURCE),window.state(path))
    p["arm"]=arm
    course.register(OUT/"points"/f"{arm}-{m}-g{g}-{seed}-{b}.json",p)
    return p

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"blend45/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    s=spec()
    course.register(OUT/"registration.json",s)
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    pools,rows=paired.pools_and_rows()
    records=[]
    def run(a,m,g,b,seed):
        p=point(a,pools,rows,m,g,b,seed,s["frontier"])
        records.append(p)
        return TARGET.exists()
    for b in STEPS:
        for g in GROUPS:
            for m in METHODS:
                for a in ARMS:
                    if run(a,m,g,b,SEED):return
    selected={}
    for g in GROUPS:
        group=[q for q in records if q["group"]==g and q["seed"]==SEED]
        best=max(group,key=paired.rank)
        alt=max((p for p in group if p["method"]!="grpo"),key=paired.rank)
        selected[str(g)]=dict(best=best,alternative=alt)
        if best["dev"]>45:
            for b in STEPS:
                for m in ("grpo",alt["method"]):
                    for a in ARMS:
                        if run(a,m,g,b,SEED+1):return
                if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),selected=selected,outcomes=records))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
