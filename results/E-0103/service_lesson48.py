"""Менять только распределение полных учебных стартов GRPO по измеренным возвратам."""
from pathlib import Path
from unittest.mock import patch
import random
import sys
import torch

from protocol import HERE,course,digest,read,SEED
from service_credit48 import load,SOURCE,BANK
from service_columns48 import ARMS
from service_window_training import state,TARGET
import service_window_training as window
from frontier_data import FOLDER
from family_report import publish
from pooled_groups import fit_pooled
import measure
import night

OUT=HERE/"lesson48"
STEPS=(2048,8192)
TEMPS=(.05,.25)
PARAMS={"cnn":ARMS["cnn"],"service":ARMS["station"]+ARMS["range"]}
LESSONS=("failure","rescue","close")

def roles():
    z,(_,_,r)=load()
    gap=z["q"].max(1,keepdim=True).values-z["q"]
    train=read(FOLDER/"train.json")["native"]
    assert len({q["task_id"] for q in train})==len(train)==960
    assert all("train" in q["name"] for q in train)
    ids=[q["task_id"] for q in train]
    def pick(mask):
        return [ids[i] for i in torch.unique(z["index"][mask]).tolist()]
    lost=z["won"]==0
    data=dict(won=pick(~lost),failure=pick(lost),rescue=pick(lost&(r.max(1).values>0)),close=pick(lost&((r>0)&(gap<=.10)).any(1)))
    assert [len(data[k]) for k in ("won","failure","rescue")]==[376,584,221]
    assert set(data["close"])<set(data["rescue"])<set(data["failure"])
    assert not set(data["won"])&set(data["failure"]) and len(data["close"])>20
    return data

class Lesson:
    def __init__(self,pools,seed):
        self.data=read(OUT/"selection.json")
        self.rng={k:random.Random(f"E103-lesson48/{seed}/{k}") for k in self.data}
        self.order={k:[] for k in self.data}
        self.i=0
        self.weak=set()
        self.lesson=None
    def begin_block(self,cfg):
        assert self.lesson in (None,cfg["lesson"])
        self.lesson=cfg["lesson"]
    def next(self):
        k="won" if self.i%2 else self.lesson
        self.i+=1
        if not self.order[k]:self.order[k]=self.rng[k].sample(self.data[k],len(self.data[k]))
        return self.order[k].pop(),k

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),selection=digest(OUT/"selection.json"),
        bank=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),code={f:digest(HERE/f) for f in ("service_near48.py","service_credit48.py",
        "service_columns48.py","service_window_training.py","night.py","objectives.py","pooled_groups.py")},
        lessons=LESSONS,params=PARAMS,temperature=TEMPS,G=4,starts=16,budgets=STEPS,lr=.000025,epochs=2,
        design="Sample alternating full native train starts from a failure subgroup and reference winners. Keep winners exactly paired. Compare all failures, failures with a verified single intervention leading to success, and subset with success within 0.1 logit of best at divergence. No teacher actions, start interventions or off-policy trajectories supplied to GRPO. Compare local CNN weights to service and public distance weights. Repeat best vs same-temperature all-failure control if >48, stop on verified 50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    data=roles()
    course.register(OUT/"selection.json",data)
    winners=[]
    for lesson in LESSONS:
        schedule=Lesson(None,SEED)
        schedule.begin_block(dict(lesson=lesson))
        tape=[schedule.next() for _ in range(1024)]
        winners.append(tape[1::2])
        for name,part in ((lesson,tape[::2]),("won",tape[1::2])):
            assert len(set(part))==min(len(data[name]),512)
            assert all(t in data[name] and k==name for t,k in part)
    assert winners[0]==winners[1]==winners[2]
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    counts={}
    for name,cols in PARAMS.items():
        with patch.object(window,"COLUMNS",cols):
            net=window.limit(window.policy(SOURCE/"weights.pt","cpu"))
            adam=torch.optim.Adam(net.parameters(),lr=.000025)
            net.head[0].weight.sum().backward()
            adam.step()
            changes=window.diff(state(SOURCE),net.state_dict())
            assert changes==128*len(set(cols))
            counts[name]=changes
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=counts,sizes={k:len(v) for k,v in data.items()},paired=512))
    print(read(OUT/"check.json"),flush=True)

def point(lesson,arm,temp,b,seed,bank,rows):
    tag=f"lesson48-{lesson}-{arm}-t{int(temp*100)}"
    initial=measure.initialize
    def initialize(name,selected):
        assert name==tag and seed==selected
        learner=initial("grpo",selected)
        learner.net.load_state_dict(torch.load(SOURCE/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups:
            assert g["weight_decay"]==0
            g["lr"]=.000025
        window.limit(learner.net)
        return learner
    cfg=dict(method="grpo",group=4,origin=tag,course="lesson48",seed=seed,budget=b,lesson=lesson,temperature=temp,starts_per_batch=16,
             learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),selection=digest(OUT/"selection.json"),source_weights=digest(SOURCE/"weights.pt"))
    with patch.object(window,"COLUMNS",PARAMS[arm]),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(b)
        changed=window.diff(state(SOURCE),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    if s["dev"]>=50:night.verify_candidate(cfg,s)
    publish()
    return dict(origin=tag,arm=arm,temp=temp,lesson=lesson,seed=seed,budget=b,changed=changed,**{k:s[k] for k in ("dev","stage","commands","updates","weights")})

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"firstband48/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    bank=read(FOLDER/"train.json")
    rows={r["task_id"]:r for r in bank["native"]}
    results=[]
    repeat=[]
    for b in STEPS:
        for t in TEMPS:
            for a in PARAMS:
                for lesson in LESSONS:
                    results.append(point(lesson,a,t,b,SEED,bank,rows))
                    if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>48:
        for b in STEPS:
            for lesson in dict.fromkeys(("failure",best["lesson"])):
                repeat.append(point(lesson,best["arm"],best["temp"],b,SEED+1,bank,rows))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
