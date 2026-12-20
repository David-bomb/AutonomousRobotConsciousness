"""Проверка полных учебных поездок, порядка старта и охвата фазы 165 без запуска обучения."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import torch

from protocol import HERE,course,digest,read,SEED
from service_closefamily48 import OUT,LESSONS,METHODS,G,T,COLS,STEPS,SOURCE
from frontier_data import FOLDER

def starts(data,lesson,seed):
    rng={k:random.Random(f"E103-serviceclose48/{seed}/{k if k=='won' else 'miss'}") for k in (lesson,"won")}
    pending={k:[]for k in rng}
    while True:
        for k in rng:
            if not pending[k]:pending[k]=rng[k].sample(data[k],len(data[k]))
            yield pending[k].pop(),k

def encode(o):
    return sha256(json.dumps(o,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def inspect(path,bank,selection,old):
    s=read(path/"summary.json")
    c=s["config"]
    lesson,m,g=c["lesson"],c["method"],c["group"]
    assert c["seed"]==SEED and c["temperature"]==T and c["starts_per_batch"]==1 and c["learning_rate"]==.000025
    assert c["family_bank"]==digest(FOLDER/"train.json") and c["selection"]==digest(OUT/"selection.json")
    assert s["initial_dev"]==48 and s["weights"]==digest(path/"weights.pt") and c["source_weights"]==digest(SOURCE/"weights.pt")
    new=torch.load(path/"weights.pt",map_location="cpu",weights_only=True)["state"]
    changed=0
    for k,W in old.items():
        assert torch.isfinite(new[k]).all()
        delta=new[k]!=W
        if k=="head.0.weight":
            changed=int(delta.sum())
            delta[:,COLS]=False
        assert not delta.any()
    dev=read(path/"dev/rides.json")
    stage=read(path/"stage/rides.json")
    assert len(dev)==len(stage)==100
    assert s["dev"]==sum(p["success"]for p in dev)
    assert s["stage"]==sum(p["qualified"]for p in stage)
    ctr=Counter()
    side=defaultdict(Counter)
    tasks=defaultdict(set)
    observed=defaultdict(set)
    lines=(path.parent/"groups.jsonl").read_bytes().splitlines()[:s["groups"]]
    schedule=starts(selection,lesson,c["seed"])
    order=[]
    first=[]
    updates=0
    assert len(lines)==s["groups"]
    for i,raw in enumerate(lines,1):
        p=json.loads(raw)
        task,kind=next(schedule)
        assert i==p["group"] and p["task"]==task and p["kind"]==kind and len(p["rides"])==g
        assert "train" in bank[task]["name"]
        order.append(task)
        if i<=2:first.append(encode(p["rides"]))
        wins=sum(t["success"]for t in p["rides"])
        varying=len(set(t["actual_return"]for t in p["rides"]))>1
        accepted=(m!="dapo" or 0<wins<g)
        assert p["wins"]==wins and p["varying"]==varying and p["accepted"]==accepted
        assert p["updates"]>=updates and (accepted or p["updates"]==updates)
        run=Counter(groups=1,accepted=int(accepted),mixed=int(0<wins<g),varying=int(varying),empty=int(wins==0),all_won=int(wins==g),updates=p["updates"]-updates)
        updates=p["updates"]
        tasks[kind].add(task)
        if wins:observed[kind].add(task)
        for t in p["rides"]:
            assert len(t["commands"])==t["steps"] and t["reward"]=="log-linear-exp"
            assert (.85<=t["actual_return"]<=1.) if t["success"] else t["actual_return"]==0.
            env=course.CourseRide(bank[task])
            for j,u in enumerate(t["commands"]):
                assert u in "01234567" and env.step(int(u))[1]==(j+1==t["steps"])
            assert env.record()==t
            run.update(rides=1,wins=t["success"],commands=t["steps"],reward=t["actual_return"],
                       bumps=t["bumps"],refuels=t["refuels"],repairs=t["repairs"])
        ctr.update(run)
        side[kind].update(run)
        assert ctr["commands"]==p["commands"]
    assert ctr["commands"]==s["commands"] and ctr["updates"]==s["updates"]
    expected=read(path/"tape-audit.json")["train"]
    for field in ("rides","commands","groups","wins","accepted"):assert ctr[field]==expected[field]
    assert ctr["varying"]==expected["varied"] and ctr["empty"]==expected["zero_finish_groups"]
    for key,v in side.items():
        v["distinct"]=len(tasks[key])
        v["ever_won"]=len(observed[key])
    return dict(method=m,g=g,lesson=lesson,dev=s["dev"],stage=s["stage"],stage_finishes=sum(p["success"]for p in stage),
                weights=s["weights"],changed=changed,dev_tape=encode({p["name"]:p["commands"]for p in dev}),counts=ctr,
                by_kind=side,source=digest(path/"summary.json"),tape=sha256(b"\n".join(lines)).hexdigest(),first=first,order=order)

def main(budget,upto):
    torch.set_num_threads(1)
    assert upto in G and budget in STEPS
    reg=read(OUT/"registration.json")
    assert reg["driver"]==digest(HERE/"service_closefamily48.py")
    assert reg["train"]==digest(FOLDER/"train.json") and reg["weights"]==digest(SOURCE/"weights.pt")
    assert reg["selection"]==digest(OUT/"selection.json")
    old=torch.load(SOURCE/"weights.pt",map_location="cpu",weights_only=True)["state"]
    bank={p["task_id"]:p for p in read(FOLDER/"train.json")["native"]}
    selection=read(OUT/"selection.json")
    assert len(bank)==960 and set(selection["visible"])<=set(selection["all"]) and set(selection["sample"])<=set(selection["all"])
    assert not set(selection["all"])&set(selection["won"])
    stats={}
    pairs={}
    for g in G:
        if g>upto:continue
        for lesson in LESSONS:
            subset=[]
            for m in METHODS:
                path=HERE/"runs"/f"{m}-g{g}-serviceclose48-{lesson}-s{SEED}-serviceclose48"/str(budget)
                p=inspect(path,bank,selection,old)
                assert p["lesson"]==lesson and p["g"]==g and p["method"]==m
                stats[path.parent.name]=p
                subset.append(p)
            shortest=min(len(p["order"])for p in subset)
            assert all(p["order"][:shortest]==subset[0]["order"][:shortest]for p in subset)
            assert len(set(p["first"][0]for p in subset))==1
            pairs[f"{lesson}-g{g}"]=dict(shortest=shortest,identical_first_group=True)
    total=Counter()
    for rec in stats.values():total.update(rec["counts"])
    record=dict(code=digest(Path(__file__)),registration=digest(OUT/"registration.json"),budget=budget,through_group=upto,
                paired=pairs,totals=total,details=stats,
                scope="Only the main seed. Includes every accepted and rejected training group up to this cumulative budget. Reconstructed simulator outcomes from all saved physical train commands. Frozen dev and stage records recounted without new rides.")
    course.register(OUT/f"matched-{budget}-g{upto}.json",record)
    print(len(stats),dict(total),Counter(p["dev"]for p in stats.values()),flush=True)
if __name__=="__main__":main(int(sys.argv[1]),int(sys.argv[2]))
