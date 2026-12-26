"""Сравнить влияние температуры выборки на обучение GRPO, LLDS и DAPO при разных размерах групп."""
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

OUT=HERE/"temperature46"
TEMPS={"cold":.10,"control":.25,"hot":.40}
PARENTS={k:LEADER for k in TEMPS}
COLUMNS=list(range(512,544))
ARMS=tuple(PARENTS)
GROUPS=(4,16,32)
LOSSES=("grpo","llds","dapo")
STEPS=(1024,4096,16384)

def spec():
    control=paired.spec()
    return dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={k:digest(f/"weights.pt") for k,f in PARENTS.items()},source={k:f.relative_to(HERE).as_posix() for k,f in PARENTS.items()},
                reference=digest(paired.OUT/"registration.json"),common=digest(HERE/"service_family41.py"),code=control["code"],
                input_code={f:digest(HERE/f) for f in ("service_plane46.py","service_wall45_transfer.py","service_window_training.py")},
                native=control["native"],achieved=control["achieved"],frontier=control["frontier"],pools=control["pools"],
                check=control["check"],arms=ARMS,columns=COLUMNS,methods=LOSSES,temperatures=TEMPS,groups=GROUPS,budgets=STEPS,lr=.000025,epochs=2,reference_temperature=.25,
                design="Same frozen 46, same native curriculum as 117, single full group at a time. Vary only training temperature at fixed objective and G. Identical transformation of saved and new action distributions, no change to greedy inference. Train only the 32 columns of agent CNN features, Adam lr=.000025, 2 epochs. Compare GRPO, LLDS and DAPO at G=4,16,32 up to 16384 physical commands. At G where best dev>46 repeat best objective plus GRPO with all three temperatures on next seed through best threshold. Stop if online dev>=50 confirmed.")

def check():
    torch.set_num_threads(1)
    s=spec()
    ref=read(paired.OUT/"registration.json")
    assert s["common"]==ref["driver"]
    assert s["code"]==ref["code"] and s["check"]==ref["check"]
    assert all(s[k]==ref[k] for k in ("native","achieved","frontier","pools","lr","epochs"))
    proof=read(HERE/"objective-check.json")
    assert s["code"]["objectives.py"]==proof["method_code"] and proof["cuda_update"].startswith("cuda")
    assert all(proof[k] for k in METHODS) and list(METHODS)==ref["methods"]
    assert len(set(COLUMNS))==len(COLUMNS)==32 and set(LOSSES).issubset(METHODS)
    assert TEMPS["control"]==ref["temperature"]
    f=torch.nn.Linear(8,8).double()
    a=torch.arange(16,dtype=torch.float64).reshape(2,8)*.1
    w=f(a).detach()
    for temp in TEMPS.values():
        effect=night.training_temperature(f,temp)
        logits=f(a)/.25
        assert torch.allclose(logits,w/temp)
        loss=-logits.log_softmax(1)[:,0].sum()
        grad=torch.autograd.grad(loss,f.weight)[0]
        expected=torch.autograd.grad(-(f(a)/.25).log_softmax(1)[:,0].sum(),f.weight)[0]
        assert torch.allclose(grad,expected)
        if effect:effect.remove()
        manual=torch.autograd.grad(-(f(a)/temp).log_softmax(1)[:,0].sum(),f.weight)[0]
        assert torch.allclose(grad,manual) and torch.equal(f(a),w)

    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for k,SOURCE in PARENTS.items():
        assert s["weights"][k]==read(SOURCE/"dev-native-cpu-replay.json")["weights"]
        assert read(SOURCE/"summary.json")["dev"]==46
        assert evaluate(SOURCE,read(SOURCE/"summary.json"),ids,stages)==s["weights"][k]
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
        assert window.diff(window.state(SOURCE),net.state_dict())==128*32
    course.register(OUT/"registration.json",s)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),objective=s["check"],
        source=s["weights"],cuda_checked=proof["gpu"],first_tasks=digest(paired.OUT/"check.json"),changed=128*32,distribution_and_gradient_verified=TEMPS))
    print(read(OUT/"check.json"),flush=True)

def point(arm,sets,rows,m,g,b,seed,trial):
    SOURCE=PARENTS[arm]
    origin="temperature46-"+arm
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
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(measure,"initialize",initialize),patch.object(night,"run",calibrated):
        p=paired.point(origin,SOURCE,base.NativeFamilySchedule,trial,sets,rows,m,g,b,seed)
        path=HERE/"runs"/f"{m}-g{g}-{origin}-s{seed}-{base.FRONT}"/str(b)
        p["changed"]=window.diff(window.state(SOURCE),window.state(path))
    assert read(path/"summary.json")["config"]["temperature"]==TEMPS[arm]
    p.update(arm=arm,temperature=TEMPS[arm])
    course.register(OUT/"points"/f"{arm}-{m}-g{g}-{seed}-{b}.json",p)
    return p

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"single46-training/complete.json").exists() and torch.cuda.is_available()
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
            for m in LOSSES:
                for a in ARMS:
                    if run(a,m,g,b,SEED):return
    selected={}
    for g in GROUPS:
        group=[q for q in records if q["group"]==g and q["seed"]==SEED]
        best=max(group,key=paired.rank)
        alt=max((p for p in group if p["method"]!="grpo"),key=paired.rank)
        selected[str(g)]=dict(best=best,alternative=alt)
        if best["dev"]>46:
            for b in STEPS:
                for m in dict.fromkeys(("grpo",best["method"])):
                    for a in ARMS:
                        if run(a,m,g,b,SEED+1):return
                if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),selected=selected,outcomes=records))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
