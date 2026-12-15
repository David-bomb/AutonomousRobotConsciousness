"""Сравнение шести методов на полных картах с близкой успешной альтернативой у сервиса."""
from pathlib import Path
from unittest.mock import patch
import random
import sys
import torch

from protocol import HERE,course,digest,read,SEED,METHODS
from service_postcredit48_v2 import load,SOURCE,BANK
from service_lesson48 import PARAMS
from service_window_training import state,TARGET
import service_window_training as window
from frontier_data import FOLDER
from family_report import publish
import llds_batched
import measure
import night

OUT=HERE/"serviceclose48"
STEPS=(2048,8192)
G=(4,16,32)
T=.10
COLS=PARAMS["service"]
LESSONS=("all","sample","visible")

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
    close=lost&((r>0)&(gap<=.10)).any(1)
    near=z["head"][:,552:615].reshape(-1,9,7)[:,:,-2:].sum((1,2))>0
    all_tasks=pick(close)
    visible=pick(close&near)
    sample=random.Random(SEED).sample(all_tasks,len(visible))
    assert len(all_tasks)==91 and len(visible)==28 and set(visible)<set(all_tasks) and set(sample)<set(all_tasks)
    winners=pick(~lost)
    assert len(winners)==373 and not set(winners)&set(all_tasks)
    return dict(won=winners,all=all_tasks,visible=visible,sample=sample)

class Lesson:
    def __init__(self,pools,seed):
        self.data=read(OUT/"selection.json")
        self.rng={k:random.Random(f"E103-serviceclose48/{seed}/{k if k=='won' else 'miss'}") for k in self.data}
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
        bank=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),diagnostic=digest(BANK/"opportunities.json"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_postcredit48_v2.py","service_lesson48.py","service_columns48.py",
        "service_window_training.py","night.py","objectives.py","llds_batched.py","family_report.py")},
        reference=digest(HERE/"family48/registration.json"),proof=digest(HERE/"objective-check.json"),
        lessons=LESSONS,params=COLS,methods=METHODS,temperature=T,groups=G,starts=1,budgets=STEPS,lr=.000025,epochs=2,
        design="From 144 alternately select one full failed training map with viable single alternative <=0.10 from greedy logit and one reference win. All 91, random sample of 28 from these 91 or 28 with at least one such decision while a station is visible. Sample uses same ordinal shuffle. Pair the winners and order of each lesson across six objectives within each G. Collect only original policy rollouts from the real start. All eight moves sampled, no anchor or forced move. Apply matched LLDS hinge from 129. Repeat best vs GRPO for all lessons on seed+1 if >48. Stop at verified 50.")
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
    proof=read(HERE/"objective-check.json")
    assert proof["cuda_update"].startswith("cuda") and all(proof[k]for k in METHODS)
    assert proof["method_code"]==digest(HERE/"objectives.py")
    assert list(METHODS)==read(HERE/"family48/registration.json")["methods"] and len(METHODS)==6
    assert all(llds_batched.check().values())
    assert len(COLS)==len(set(COLS))==20
    counts={}
    for name,cols in [("service",COLS)]:
        with patch.object(window,"COLUMNS",cols):
            net=window.limit(window.policy(SOURCE/"weights.pt","cpu"))
            adam=torch.optim.Adam(net.parameters(),lr=.000025)
            net.head[0].weight.sum().backward()
            adam.step()
            changes=window.diff(state(SOURCE),net.state_dict())
            assert changes==128*len(set(cols))
            counts[name]=changes
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=counts,sizes={k:len(v) for k,v in data.items()},paired=512,overlap=len(set(data['visible'])&set(data['sample'])),matched_llds=True))
    print(read(OUT/"check.json"),flush=True)

def point(lesson,m,g,b,seed,bank,rows):
    tag=f"serviceclose48-{lesson}"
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
    cfg=dict(method=m,group=g,origin=tag,course="serviceclose48",seed=seed,budget=b,lesson=lesson,temperature=T,starts_per_batch=1,
             learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),selection=digest(OUT/"selection.json"),source_weights=digest(SOURCE/"weights.pt"))
    with patch.object(window,"COLUMNS",COLS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",llds_batched.fit):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(b)
        changed=window.diff(state(SOURCE),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    if s["dev"]>=50:night.verify_candidate(cfg,s)
    publish()
    return dict(origin=tag,method=m,group=g,lesson=lesson,seed=seed,budget=b,changed=changed,**{k:s[k] for k in ("dev","stage","commands","updates","weights")})

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"cem48/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    bank=read(FOLDER/"train.json")
    rows={r["task_id"]:r for r in bank["native"]}
    results=[]
    repeat=[]
    for b in STEPS:
        for g in G:
            for m in METHODS:
                for lesson in LESSONS:
                    results.append(point(lesson,m,g,b,SEED,bank,rows))
                    if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>48:
        for b in STEPS:
            for m in dict.fromkeys(("grpo",best["method"])):
                for lesson in LESSONS:
                    repeat.append(point(lesson,m,best["group"],b,SEED+1,bank,rows))
                    if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
