"""Сравнить более длительное обучение устойчивых групп связей и контроль CNN."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import measure
import service_window_training as window
from service_merge48 import A,B,ONLINE_COLS
from service_window_training import ONLINE,TARGET,state
from service_symmetry47 import COLUMNS
from own_grpo_transfer import transfer
from frontier_data import FOLDER
from verify_series import evaluate

OUT=HERE/"long48"
ONLINE=(8192,32768)
PARENTS={"grpo":A,"gspo":B}
ARMS={"cnn":ONLINE_COLS,"start":[623],"range":[548,550],"station":COLUMNS[8:]+[585,586]}

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={k:digest(f/"weights.pt") for k,f in PARENTS.items()},
        code={f:digest(HERE/f) for f in ("service_merge48.py","service_symmetry47.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        arms=ARMS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Direct pooled GRPO from confirmed GRPO and GSPO snapshots at 48. Independent longer schedule starting at the same two donors. Full pooled batches up to first boundary 8192 without the earlier 1024 or 4096 flush. Four parameter subsets selected after 149. Continue to 32768 with the same optimizer. Restrict changes to input weights of hidden layer, never to actions. Fresh Adam per pair. Repeat best vs local CNN from same donor on next seed if >48, stop on verified 50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for folder in PARENTS.values():
        s=read(folder/"summary.json")
        assert s["dev"]==48 and s["weights"]==evaluate(folder,s,ids,stages)==read(folder/"dev-native-cpu-replay.json")["weights"]
    checks={}
    for arm,cols in ARMS.items():
        assert len(set(cols))==len(cols) and all(0<=c<627 for c in cols)
        with patch.object(window,"COLUMNS",cols):
            net=window.limit(window.policy(A/"weights.pt","cpu"))
            opt=torch.optim.Adam(net.parameters(),lr=.000025)
            net.head[0].weight.sum().backward()
            opt.step()
            checks[arm]=window.diff(state(A),net.state_dict())
            assert checks[arm]==128*len(cols)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=checks,verified=2))
    print(read(OUT/"check.json"),flush=True)

def online(parent,arm,b,seed):
    donor=PARENTS[parent]
    tag=f"long48-{parent}-{arm}"
    initial=measure.initialize
    def initialize(name,selected):
        learner=initial(name,selected)
        assert not learner.optim.state and all(g["weight_decay"]==0 for g in learner.optim.param_groups)
        window.limit(learner.net)
        return learner
    with patch.object(window,"COLUMNS",ARMS[arm]),patch.object(measure,"initialize",initialize):
        rec,=transfer(tag,donor,[b],seed)
        path=HERE/"runs"/f"grpo-g4-{tag}-s{seed}-elite-transfer"/str(b)
        changed=window.diff(state(donor),state(path))
    report=dict(origin=tag,parent=parent,arm=arm,seed=seed,changed=changed,**rec)
    course.register(OUT/"online"/f"{tag}-{seed}-{b}.json",report)
    return report

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"start48-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    results=[]
    repeat=[]
    for b in ONLINE:
        for arm in ARMS:
            for p in PARENTS:
                results.append(online(p,arm,b,SEED))
                if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>48:
        for b in ONLINE:
            for arm in dict.fromkeys(("cnn",best["arm"])):
                repeat.append(online(best["parent"],arm,b,SEED+1))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
