"""Сопоставить последовательности поездок на учебных картах с обязательным объездом."""
from pathlib import Path
import sys
import json
from collections import Counter
import random
from unittest.mock import patch
import torch

from protocol import HERE,digest,read,SEED,course,METHODS
import night
import measure
import llds_batched
from service_closefamily48 import COLS,FOLDER
from service_fullfail48 import OUT as DATA,verified
from service_secondnative48 import OUT as PAIRED
from service_post49 import PARENTS,source
from service_sequence49 import OUT as SEQ
from service_cycle48 import OUT as TRIAL
from service_window_training import state,TARGET
import service_window_training as window
from service_by_groups48 import run_locked
from family_report import publish

OUT=HERE/"requiredlesson49"
PREVIOUS="first100"
LESSONS=("one","two","open","grow","ordinary")
G=4
T=.25
SEEDS=(SEED,SEED+1)
COUNTS=(14,42)

def prepare():
    rows=read(FOLDER/"train.json")["native"]
    assert all("train" in t["name"]for t in rows)
    first,(a,b,reward)=verified()
    assert read(TRIAL/"result.json")["records"]==digest(TRIAL/"parents.json")
    original=read(TRIAL/"parents.json")
    assert [t["task_id"]for t in original]==[t["task_id"]for t in rows]
    assert read(PAIRED/"result.json")["selected"]==digest(PAIRED/"selected.json")
    second={int(i):p for i,p in read(PAIRED/"selected.json").items()}
    assert len(second)==7
    tapes={tag:source(tag)[1]for tag in PARENTS}
    groups={k:[]for k in ("one","two","open","ordinary","won")}
    for i,(r,t)in enumerate(zip(rows,original,strict=True)):
        kind=r["task_id"]
        count=sum(p[i]["success"]for p in tapes.values())
        if r["shortest"]==r["feasible_length"]:
            if count==0:groups["ordinary"].append(kind)
            continue
        assert r["shortest"]<r["feasible_length"]
        if t["status"]=="SUCCESS":
            if count==2:groups["won"].append(kind)
            continue
        if count!=0:continue
        if reward[first["index"]==i].any():groups["one"].append(kind)
        elif i in second:
            assert second[i]["task"]==kind and second[i]["ride"]["success"]
            groups["two"].append(kind)
        else:groups["open"].append(kind)
    assert len(groups["won"])==8 and len(groups["two"])==7 and len(groups["open"])==29
    assert len(groups["one"])>=14 and len(groups["ordinary"])>=21
    return groups

def plans(seed,groups):
    rng=random.Random(f"E103-requiredlesson49/{seed}")
    choice={k:rng.sample(v,7)for k,v in groups.items()}
    perms=[rng.sample(range(7),7)for _ in range(3)]
    def deck(keys):
        return [choice[k][j]for k,order in zip(keys,perms,strict=True)for j in order]
    wins=deck(["won"]*3)
    orders={}
    for lesson in LESSONS:
        hard=deck(["one","two","open"] if lesson=="grow" else [lesson]*3)
        orders[lesson]=[p for x,y in zip(hard,wins,strict=True)for p in ([x,"miss"],[y,"won"])]
    return choice,orders

class Lesson:
    def __init__(self,pools,seed):
        self.seed=seed
        self.i=0
        self.order=None
        self.weak=set()
    def begin_block(self,cfg):
        p=read(OUT/"orders.json")[str(self.seed)][cfg["lesson"]]
        assert self.order is None or self.order==p
        self.order=p
    def next(self):
        item=self.order[self.i]
        self.i+=1
        return item

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,seeds=SEEDS,weights={tag:digest(p/"weights.pt")for tag,p in PARENTS.items()},
        first=digest(DATA/"result.json"),paired=digest(PAIRED/"result.json"),original=digest(TRIAL/"result.json"),previous=digest(SEQ/"result.json"),
        train=digest(FOLDER/"train.json"),selection=digest(OUT/"selection.json"),orders=digest(OUT/"orders.json"),
        code={f:digest(HERE/f)for f in ("service_fullfail48.py","service_secondnative48.py","service_post49.py","service_sequence49.py",
             "service_by_groups48.py","service_window_training.py","night.py","objectives.py","llds_batched.py","family_report.py")},
        lessons=LESSONS,params=COLS,methods=["grpo"],temperature=T,groups=[G],starts=1,group_budget=COUNTS,lr=.000025,epochs=2,
        design="Both online G4 49 actors of phase 170. Matched failed training maps requiring a service detour. Grade by outcomes after one or two replacements of a separate reference policy from 144. Compare one, two, still open, progression from one to two to open, and non-detour baseline. Alternating with the same seven unassisted detour successes per seed. Seven problems before repetitions. Two seeds, one and three passes on the identical starts for each policy. Actual GRPO on the 20 service inputs, no teacher actions, no evaluation data, no deliberate changes during the rides. Commands counted in full. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    for tag in PARENTS:
        path=PARENTS[tag]
        assert read(path/"dev-native-cpu-replay.json")["weights"]==digest(path/"weights.pt")
        assert read(path/"summary.json")["dev"]==49
    assert len(COLS)==20
    groups=prepare()
    assert sum(map(len,groups.values()))==len(set(t for v in groups.values()for t in v))
    selections={}
    orders={}
    for seed in SEEDS:
        choice,order=plans(seed,groups)
        assert order["grow"][:14]==order["one"][:14]
        for k,deck in order.items():
            assert len(deck)==42 and deck[1::2]==order["two"][1::2]
            assert len({t for t,s in deck})==(28 if k=="grow"else 14)
            assert all(t in groups["won"] if s=="won"else t not in groups["won"] for t,s in deck)
        selections[str(seed)]=choice
        orders[str(seed)]=order
    course.register(OUT/"orders.json",orders)
    course.register(OUT/"selection.json",selections)
    for seed in SEEDS:
        for lesson in LESSONS:
            scheduler=Lesson(None,seed)
            for n in COUNTS:
                scheduler.begin_block(dict(lesson=lesson))
                while scheduler.i<n:
                    assert orders[str(seed)][lesson][scheduler.i]==scheduler.next()
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),eligible={k:len(v)for k,v in groups.items()},
        groups=max(COUNTS),control_prefix=14,matched_winners=True))
    print(read(OUT/"check.json"),flush=True)

def point(m,lesson,cap,seed,bank,rows,origin):
    SOURCE=PARENTS[origin]
    g=G
    tag=f"{OUT.name}-{origin}-{lesson}"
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
    cfg=dict(method=m,group=g,origin=tag,course=OUT.name,seed=seed,planned_groups=cap,lesson=lesson,temperature=T,starts_per_batch=1,
             learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),selection=digest(OUT/"selection.json"),
             source_weights=digest(SOURCE/"weights.pt"),group_plan=digest(OUT/"registration.json"))
    with patch.object(window,"COLUMNS",COLS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"run_locked",run_locked):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(s["commands"])
        changed=window.diff(state(SOURCE),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    assert s["groups"]==cap and s["config"]==dict(cfg,budget=s["commands"])
    tape=[json.loads(line)for line in (path.parent/"groups.jsonl").read_bytes().splitlines()[:cap]]
    assert [[p["task"],p["kind"]]for p in tape]==read(OUT/"orders.json")[str(seed)][lesson][:cap]
    if s["dev"]>=50:night.verify_candidate(s["config"],s)
    publish()
    return dict(origin=tag,initial=origin,method=m,group=g,lesson=lesson,seed=seed,budget=s["commands"],planned_groups=cap,changed=changed,
                **{k:s[k]for k in ("dev","stage","commands","updates","weights")})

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
    for s,record in zip(SEEDS,(results,repeat),strict=True):
        for cap in COUNTS:
            for key in PARENTS:
                for lesson in LESSONS:
                    record.append(point("grpo",lesson,cap,s,bank,rows,key))
                    if TARGET.exists():return
            # The two curricula share the complete first pass for an exact paired comparison.
            if cap==COUNTS[0]:
                for key in PARENTS:
                    m="grpo"
                    first=[p for p in record if p["initial"]==key and p["lesson"] in ("one","grow") and p["planned_groups"]==cap]
                    assert len(first)==2
                    metrics={k:first[0][k]==first[1][k]for k in ("dev","commands","updates","stage","weights")}
                    logs=[HERE/"runs"/f'{m}-g{G}-{p["origin"]}-s{s}-{OUT.name}'/"groups.jsonl"for p in first]
                    traces=[[json.loads(l)["rides"] for l in p.read_bytes().splitlines()[:cap]]for p in logs]
                    assert len(traces[0])==len(traces[1])==cap and traces[0][0]==traces[1][0]
                    course.register(OUT/f"paired-{key}-{s}.json",dict(metrics=metrics,identical=int(sum(a==b for a,b in zip(*traces,strict=True))),groups=cap))
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
