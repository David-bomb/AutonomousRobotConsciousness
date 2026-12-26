"""Фаза 80. Повысить частоту участков до первой услуги либо после неё на собственных успешных поездках."""
from collections import Counter
from hashlib import blake2b
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import elite_initializer as prep
from frontier_data import FOLDER
import iterated_native as base
from iterated_native_data import NEW
from leader_frontier import ACTOR
from protocol import HERE, SEED, course, digest, read
from trace_loops import OUT as TRACES
from transfer_nominees import transfer_nominees

OUT=HERE/"service-time-sampling"
ARMS=("approach","departure")
TARGET=HERE/"verified-target.json"


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
              data=digest(base.OUT/"data.json"),banks=digest(base.OUT/"banks.json"),control=digest(base.OUT/"complete.json"),
              train=digest(FOLDER/"train.json"),probe=digest(FOLDER/"probe.json"),
              code={f:digest(HERE/f) for f in ("elite_initializer.py","iterated_native.py","transfer_nominees.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
              arms=ARMS,batch=prep.BATCH,steps=prep.STEPS,lr=.0001,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
              design="Same 655 native train successes and exact uniform control draw as iter-expanded. Replace time with probability .5 on rides with a service, either uniformly through first visit or strictly after it. Identical route and orientation, native finish return and initial online28. Select each by held40/d32/d16/fewer updates. Fresh online GRPO, check dev100 and stage100, stop after verified 50/100.")
    course.register(OUT/"registration.json",spec)
    return spec


def draw_time(uniform,bounds,split,arm):
    key=blake2b(uniform.astype("<i8").tobytes(),digest_size=16,person=b"E103-time").digest()
    aux=np.random.default_rng(int.from_bytes(key,"little"))
    code=np.searchsorted(bounds[1:],uniform,side="right")
    first=split[code//8]
    keep=(first>0)&(aux.random(len(code))<.5)
    begin=bounds[code]
    cut=begin+first
    lo,hi=(begin,cut) if arm=="approach" else (cut,bounds[code+1])
    sampled=lo+((hi-lo)*aux.random(len(code))).astype(np.int64)
    return np.where(keep,sampled,uniform)


def check():
    spec=register()
    raw,arms,bounds,_,ids=base.load()
    assert len(set(ids))==655 and len(read(FOLDER/"probe.json")["native"])==40
    native={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    added=read(NEW/"complete.json")["additional_native"]
    count=Counter()
    split=[]
    turns=read(HERE/"turn-decisions/registration.json")
    assert turns["additional"]==digest(NEW/"complete.json") and turns["donor"]==spec["weights"]
    for i,tid in enumerate(ids):
        row=native[tid]
        src=added[tid]["native"] if tid in added else read(TRACES/"cases"/(tid+".json"))["raw"]
        assert "train" in row["name"] and src["name"]==row["name"] and src["success"]
        prof=read(HERE/"turn-decisions/cases"/(tid+".json"))
        commands=src["commands"]
        assert prof["commands"]==commands and (np.diff(bounds[8*i:8*i+9])==len(commands)).all()
        ride=course.CourseRide(row)
        first=0
        for t,a in enumerate(commands,1):
            _,end=ride.step(int(a))
            assert end==(t==len(commands))
            if not first and ride.services: first=t
        assert ride.record()==src and first<len(commands)
        split.append(first)
        typ="optional" if row["shortest"]<=min(row["fuel"],2*row["health"]) else ("on_path" if row["shortest"]==ride.shortest else "detour")
        count[typ]+=1
        if first:
            count["visited"]+=1
            for arm,idx in zip(ARMS,(slice(0,first),slice(first,None)),strict=True):
                count[arm]+=len(commands[idx])
                count[arm+"_match"]+=sum(a==int(b) for a,b in zip(prof["greedy"][idx],commands[idx],strict=True))
    splits=np.array(split,dtype=np.int64)
    rng=np.random.default_rng(SEED)
    for _ in range(500):
        u=base.sample(rng,arms["expanded"],bounds)
        orig=np.searchsorted(bounds[1:],u,side="right")
        count["draws"]+=len(u)
        for arm in ARMS:
            v=draw_time(u,bounds,splits,arm)
            assert np.array_equal(v,draw_time(u,bounds,splits,arm))
            assert np.array_equal(np.searchsorted(bounds[1:],v,side="right"),orig)
            off=v-bounds[orig]
            cut=splits[orig//8]
            valid=off<cut if arm=="approach" else off>=cut
            assert np.all((u==v)|((cut>0)&valid))
            count[arm+"_replaced"]+=int((u!=v).sum())
    assert all(count[arm+"_replaced"]>count["draws"]*.2 for arm in ARMS)
    paired=[x for x in read(base.OUT/"complete.json")["outcomes"] if x["origin"]=="iter-expanded"]
    assert [x["budget"] for x in paired]==list(base.ONLINE)
    for x in paired:
        key=HERE/"runs/grpo-g4-iter-expanded-s95002-elite-transfer"/str(x["budget"])
        assert x["weights"]==digest(key/"weights.pt") and read(key/"summary.json")["dev"]==x["dev"]
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),stats=count,cuts=split,ids=ids,control=paired))
    print(count,flush=True)


def main():
    if TARGET.exists() or (OUT/"complete.json").exists(): return
    assert (HERE/"service-skills-v1/margin-order/complete.json").exists()
    assert torch.cuda.is_available()
    spec=register()
    info=read(OUT/"check.json")
    assert info["registration"]==digest(OUT/"registration.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    data,arms,bounds,_,ids=base.load()
    assert ids==info["ids"] and len(ids)==655
    splits=np.asarray(info["cuts"])
    held=read(FOLDER/"probe.json")
    records=[]
    for step in prep.STEPS:
        for arm in ARMS:
            name=OUT/arm
            course.register(name/"registration.json",dict(common=info["registration"],arm=arm,check=digest(OUT/"check.json")))
            def draw(rng,opts,bounds):
                return draw_time(base.sample(rng,opts,bounds),bounds,splits,arm)
            with patch.object(prep,"OUT",name),patch.object(prep,"PARENT",ACTOR),patch.object(prep,"draw",draw):
                p=prep.train("warm",step,data,arms["expanded"],bounds,held)
            records.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={"svtime-"+arm:max((p for p in records if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for arm in ARMS}
    course.register(OUT/"nominations.json",dict(points=records,nominees=nominees))
    def parent(p):
        return OUT/p["arm"]/"models/warm"/str(p["step"])
    results=transfer_nominees(nominees,base.ONLINE,parent)
    if results is not None and not TARGET.exists():
        course.register(OUT/"complete.json",dict(registration=info["registration"],control=info["control"],outcomes=results))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: main()
    else: raise SystemExit("Use --check or no arguments")
