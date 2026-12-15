"""Перенос первых ходов с новой сессии из середины пройденного учебного маршрута."""
from collections import defaultdict, Counter
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import numpy as np

from protocol import HERE,course,digest,read,SEED
from midway_examples import OUT as BANK
from early_family39 import LEADER
from frontier_data import FOLDER
from repeated_ride_training import PackedGrids
import paired_policy_student as paired
from second_policy_decisions import OUT as ANCHORS
import elite_budget_checkpoint as trainer
from own_grpo_transfer import transfer

OUT=HERE/"midway-training"
ARMS=("ongoing","restart","four")
STEPS=(16,128,512,2048)
ONLINE=(1024,4096,16384)


def register():
    spec=dict(driver=digest(Path(__file__)),bank=digest(BANK/"data.json"),source=digest(LEADER/"weights.pt"),
              train=digest(FOLDER/"train.json"),anchors=digest(ANCHORS/"data.json"),ordinary=digest(paired.original.OUT/"data.json"),
              software={n:digest(HERE/n)for n in ("paired_policy_student.py","consensus_student.py","elite_budget_checkpoint.py",
                          "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py","midway_examples.py")},
              device="cuda",seed=SEED,steps=STEPS,online=ONLINE,arms=ARMS,T=.25,lr=.0001,batch=96,
              design="Same online39 initialization, same fresh Adam, same 48 successful native actions + 24 occupancy "
                     "anchors as side-passage student. Sample 12 short and 12 long physically verified pairs, family "
                     "then parent then orientation. Ongoing sees action from original view at cut. Restart sees same "
                     "action from fresh A at cut. Four sees uniformly one of first four actions from fresh A. "
                     "Same observed minimum of the two returns as paired sample weight. Same weighted cross entropy. "
                     "Nominate per arm by native40/d32/d16/earlier and one overall by dev/stage/earlier. Transfer "
                     "each distinct pick through standard G4 x16 GRPO lr .000025. Repeat overall leader above 39 and "
                     "ongoing comparator to its best budget with online seed+1. Stop at verified online dev50.")
    assert read(LEADER/"dev-native-cpu-replay.json")["weights"]==spec["source"]
    course.register(OUT/"registration.json",spec)
    return spec


def load():
    with patch.object(paired,"OUT",ANCHORS):
        base,prior,options,_=paired.load()
    meta=read(BANK/"data.json")
    parts=defaultdict(list)
    for info in meta["shards"]:
        f=BANK/"shards"/info["file"]
        assert digest(f)==info["sha"] and digest(f.with_suffix(".json"))==info["receipt"]
        with np.load(f,allow_pickle=False)as data:
            for k in data.files:parts[k].append(data[k])
    right={k:np.concatenate(v) for k,v in parts.items()}
    right["grids"]=PackedGrids(right.pop("packed_grid"))
    offset=len(base["action"])
    samples={k:paired.Joined(base[k],right[k],offset)for k in ("grids","geometry","local")}
    # Первые восемь строк таблицы целевых распределений — единичные действия.
    table=prior["hard"]
    assert torch.equal(table[:8],torch.eye(8)) and len(right["action"])==49200
    for k in ("action","reward"):samples[k]=np.r_[base[k],right[k]]
    strata={k:defaultdict(list) for k in ("short","long")}
    for i,tag in enumerate(meta["pairs"]):strata[tag["band"]][tag["family"]].append(i)
    panels=[[m[f] for f in sorted(m)]for m in strata.values()]
    return samples,table,(options,offset,panels),right


def sample(rng,options,arm):
    original,offset,panels=options
    indices=paired.draw(rng,original,None)
    aux=np.random.Generator(rng.bit_generator.jumped())
    k=72
    for panel in panels:
        for i in aux.integers(len(panel),size=12):
            parents=panel[i]
            p=parents[aux.integers(len(parents))]
            ori=aux.integers(8)
            j=aux.integers(4)
            slot=0 if arm=="ongoing" else 1 if arm=="restart" else 1+j
            indices[k]=offset+40*p+5*ori+slot
            k+=1
    assert k==96
    return indices


def check():
    torch.set_num_threads(1)
    spec=register()
    data,table,options,raw=load()
    offset=options[1]
    shapes=raw["geometry"].reshape(-1,5,6)
    assert np.array_equal(shapes[:,0],shapes[:,1])
    moves=raw["action"].reshape(-1,5)
    assert np.array_equal(moves[:,0],moves[:,1]) and moves.min()>=0 and moves.max()<=7
    tags=read(BANK/"data.json")["pairs"]
    streams=[np.random.default_rng(SEED) for _ in ARMS]
    original=np.random.default_rng(SEED)
    coverage=Counter()
    parents=set()
    for i in range(2048):
        x,y,z=[sample(g,options,a) for g,a in zip(streams,ARMS,strict=True)]
        a=paired.draw(original,options[0],None)
        assert all(g.bit_generator.state==original.bit_generator.state for g in streams)
        assert all(np.array_equal(w[:72],a[:72])for w in (x,y,z))
        assert np.all(y[72:]==x[72:]+1)and np.all((z[72:]>=y[72:])&(z[72:]<=y[72:]+3))
        assert np.array_equal(data["action"][x],data["action"][y])
        assert all(np.array_equal(data["reward"][x],data["reward"][w])for w in (y,z))
        p=(x[72:]-offset)//40
        assert [tags[j]["band"]for j in p]==["short"]*12+["long"]*12
        parents.update(p.tolist())
        coverage.update(map(int,z[72:]-y[72:]))
        if i<8:
            for w in (x,y,z):
                assert data["grids"][w].shape==(96,64,64)
                target=table[data["action"][w]]
                assert torch.allclose(target.sum(1),torch.ones(96),atol=2e-6)
    assert len(coverage)==4 and len(parents)==1230
    check=dict(registration=digest(OUT/"registration.json"),driver=spec["driver"],equal_batches=2048,paired_rows=2048*24,
               all_pairs=len(parents),offsets={str(k):v for k,v in sorted(coverage.items())})
    course.register(OUT/"check.json",check)
    print(check,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():return
    torch.set_num_threads(1)
    spec=register()
    assert torch.cuda.is_available() and read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    data,table,options,_=load()
    table=table.cuda()
    held=read(FOLDER/"probe.json")
    points=[]
    for step in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,data=spec["bank"],common=digest(OUT/"registration.json")))
            def draw(rng,opts,unused):return sample(rng,opts,arm)
            def loss(q,idx,weight):return paired.cross_entropy(q,table[idx],weight)
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",LEADER),patch.object(trainer,"draw",draw),patch.object(trainer,"objective",loss):
                p=trainer.train("warm",step,data,options,None,held)
            points.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                               **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,table,_
    choices=[max((p for p in points if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"]))for a in ARMS]
    overall=max(points,key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if overall not in choices:choices.append(overall)
    course.register(OUT/"nominations.json",dict(points=points,choices=choices))
    online=[]
    def one(j,b,seed):
        p=choices[j]
        name=f"midway-{p['arm']}-{p['step']}"
        parent=OUT/p["arm"]/"models/warm"/str(p["step"])
        result=transfer(name,parent,[b],seed)[0]
        folder=f"runs/grpo-g4-{name}-s{seed}-elite-transfer/{b}"
        assert read(HERE/folder/"summary.json")["config"]["source_weights"]==p["weights"]
        online.append(dict(choice=j,seed=seed,arm=p["arm"],folder=folder,**result))
        return (HERE/"verified-target.json").exists()
    for b in ONLINE:
        for j in range(len(choices)):
            if one(j,b,SEED):return
    best=max(online,key=lambda v:(v["dev"],v["stage"],-v["budget"]))
    if best["dev"]>39:
        for b in ONLINE:
            for j in sorted({0,best["choice"]}):
                if one(j,b,SEED+1):return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=online))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    else:main()
