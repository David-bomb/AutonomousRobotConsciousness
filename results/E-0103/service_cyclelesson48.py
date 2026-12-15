"""Равное число групп на примерах до цикла, внутри цикла и без повторов."""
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
from service_closefamily48 import OUT as BASE,SOURCE,COLS,T,FOLDER
from service_cycle48 import OUT as TRIAL
from service_window_training import state,TARGET
import service_window_training as window
from service_by_groups48 import run_locked
from family_report import publish

OUT=HERE/"cyclelesson48"
PREVIOUS="strength48"
ALG=("grpo","gspo")
LESSONS=("within","before","plain","grow")
G=4
SEEDS=(SEED,SEED+1)
COUNTS=(22,66)

def prepare():
    receipt=read(TRIAL/"result.json")
    assert receipt["registration"]==digest(TRIAL/"registration.json")and receipt["records"]==digest(TRIAL/"parents.json")
    assert read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    rows=read(TRIAL/"parents.json")
    selected=read(BASE/"selection.json")
    within=[row for row in rows if row["values"]["close_within"]]
    others=[row for row in rows if row["period"]and row["values"]["close_any"]and not row["values"]["close_within"]]
    plain=[row for row in rows if not row["period"]and row["values"]["close_any"]]
    assert (len(within),len(others),len(plain))==(11,22,58)
    assert set(selected["all"])=={r["task_id"] for r in within+others+plain}
    data=read(FOLDER/"train.json")["native"]
    assert [r["task_id"]for r in rows]==[x["task_id"]for x in data]
    assert all("train"in x["name"]for x in data)
    assert {r["task_id"] for r in rows if r["values"]["won"]}==set(selected["won"])
    return selected,within,others,plain

def plans(seed,info):
    selected,within,others,plain=info
    rng=random.Random(f"E103-cyclelesson48/match/{seed}")
    def match(cases,match_limit):
        remain=list(cases)
        ids=[]
        for row in within:
            eligible=[p for p in remain if p["status"]==row["status"]]
            if not eligible:
                assert not match_limit and row["status"]=="LIMIT"
                eligible=remain
            p=rng.choice(eligible)
            remain.remove(p)
            ids.append(p["task_id"])
        return ids
    ids=[p["task_id"]for p in within]
    groups=dict(within=ids,before=match(others,True),plain=match(plain,False))
    groups["grow"]=ids
    rest=rng.sample([t for t in selected["all"]if t not in ids],22)
    winners=rng.sample(selected["won"],33)
    indexes=[rng.sample(range(11),11)for _ in range(3)]
    result={}
    for k,data in groups.items():
        hard=[data[j]for p in indexes for j in p]
        if k=="grow":hard[11:]=rest
        result[k]=[entry for j in range(33)for entry in ([hard[j],"miss"],[winners[j],"won"])]
    return groups,result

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
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,seeds=SEEDS,weights=digest(SOURCE/"weights.pt"),
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),selection=digest(OUT/"selection.json"),
        precedence=digest(BASE/"selection.json"),orders=digest(OUT/"orders.json"),
        code={f:digest(HERE/f)for f in ("service_cycle48.py","service_by_groups48.py","service_window_training.py","night.py","objectives.py","llds_batched.py","family_report.py")},
        lessons=LESSONS,params=COLS,methods=ALG,temperature=T,groups=[G],starts=1,group_budget=COUNTS,lr=.000025,epochs=2,
        design="Same actual starts and actors as 165 with measured alternative gap <=.10. Compare the 11 with known choice inside cycle to 11 only found earlier with same terminal status counts, 11 without repeats (no LIMIT possible), and widening only after the identical first 11 inside. Alternate each with a previous victory, same 33 winners per seed. Evaluate at 22 and 66 groups, after one and three passes. Two seeds, GRPO and GSPO G4. Cost in commands deliberately free, stored as actual. All moves sampled by the policy. Stop only at verified 50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    info=prepare()
    assert T==.1 and len(COLS)==20
    labels={x["task_id"]:x["status"]for x in read(TRIAL/"parents.json")}
    selections={}
    orders={}
    strata={}
    for seed in SEEDS:
        groups,res=plans(seed,info)
        selections[str(seed)]=groups
        orders[str(seed)]=res
        assert res["grow"][:22]==res["within"][:22]
        assert len({k for p in LESSONS[:3]for k in groups[p]})==33
        assert Counter(labels[m]for m in groups["before"])==Counter(labels[m]for m in groups["within"])
        strata[str(seed)]={k:dict(Counter(labels[m]for m in data))for k,data in groups.items()}
        for k,seq in res.items():
            assert seq[1::2]==res["within"][1::2]
            assert len({t for t,s in seq})==(66 if k=="grow" else 44)
            assert all(t in info[0]["won"if s=="won"else "all"] for t,s in seq)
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
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),strata=strata,groups=max(COUNTS),
        within_control_prefix=22,matched_winners=True))
    print(read(OUT/"check.json"),flush=True)

def point(m,lesson,cap,seed,bank,rows):
    g=G
    tag=f"cyclelesson48-{lesson}"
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
    return dict(origin=tag,method=m,group=g,lesson=lesson,seed=seed,budget=s["commands"],planned_groups=cap,changed=changed,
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
            for m in ALG:
                for lesson in LESSONS:
                    record.append(point(m,lesson,cap,s,bank,rows))
                    if TARGET.exists():return
            # The two curricula share the complete first pass for an exact paired comparison.
            if cap==COUNTS[0]:
                for m in ALG:
                    first=[p for p in record if p["method"]==m and p["lesson"] in ("within","grow") and p["planned_groups"]==cap]
                    assert len(first)==2
                    metrics={k:first[0][k]==first[1][k]for k in ("dev","commands","updates","stage","weights")}
                    logs=[HERE/"runs"/f'{m}-g{G}-{p["origin"]}-s{s}-{OUT.name}'/"groups.jsonl"for p in first]
                    traces=[[json.loads(l)["rides"] for l in p.read_bytes().splitlines()[:cap]]for p in logs]
                    assert len(traces[0])==len(traces[1])==cap and traces[0][0]==traces[1][0]
                    course.register(OUT/f"paired-{m}-{s}.json",dict(metrics=metrics,identical=int(sum(a==b for a,b in zip(*traces,strict=True))),groups=cap))
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
