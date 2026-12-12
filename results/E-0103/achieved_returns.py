"""Подготовить реализованные возвраты на исходных и фактически посещённых учебных целях."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np

from achieved_inventory import OUT as MAPS, SOURCE
from frontier_data import FOLDER
from protocol import HERE, course, digest, read
from policy_impl import SIDE, encode

OUT=HERE/"return-pretraining"
SAMPLES=12
SHARD=32


def examples(row,record,length,seed):
    """Вернуть только штатные наблюдения перед физически выполненными командами."""
    rng=random.Random(seed)
    chosen={0,length-1}
    chosen.update(rng.sample(range(1,max(1,length-1)),min(SAMPLES-len(chosen),max(0,length-2))))
    ride=course.CourseRide(row)
    kept=[]
    for t in range(length):
        a=int(record["commands"][t])
        if t in chosen:
            kept.append((*encode(ride.view()),a,length-1-t))
        done=ride.step(a)[1]
        assert done==(t==length-1)
    actual=ride.record()
    assert len(kept)==min(SAMPLES,length)
    assert actual["steps"]==len(actual["commands"])==length and actual["reward"]=="log-linear-exp"
    return kept,actual


def save_shard(index,chunk,count,receipts):
    directory=OUT/"shards"
    directory.mkdir(parents=True,exist_ok=True)
    dest=directory/f"{index:02}.npz"
    manifest=directory/f"{index:02}.json"
    arrays={k:[] for k in ("geometry","local","action","remaining","reward","augmented","parent")}
    grids=np.zeros((len(chunk),SIDE,SIDE),dtype=np.uint8)
    for i,(cells,geom,local,a,remaining,reward,aug,p) in enumerate(chunk):
        h,w=cells.shape
        grids[i,:h,:w]=cells
        for k,v in zip(arrays,(geom,local,a,remaining,reward,aug,p),strict=True):
            arrays[k].append(v)
    types=(np.int16,np.float32,np.uint8,np.int32,np.float32,np.uint8,np.int16)
    packed={k:np.asarray(v,dtype=t) for (k,v),t in zip(arrays.items(),types,strict=True)}
    if not dest.exists():
        tmp=dest.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez_compressed(file,grids=grids,**packed)
        tmp.replace(dest)
    else:
        with np.load(dest,allow_pickle=False) as data:
            assert np.array_equal(data["grids"],grids) and all(np.array_equal(data[k],v) for k,v in packed.items())
    course.register(manifest,dict(data=digest(dest),counts=count,rides=receipts,states=len(chunk)))
    return dict(data=digest(dest),manifest=digest(manifest),states=len(chunk),counts=count)


def main():
    source=HERE/"runs"/SOURCE/"groups.jsonl"
    inv=read(MAPS/"inventory.json")
    assert digest(source)==read(MAPS/"inventory-registration.json")["tape"]
    native={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    achieved=read(MAPS/"train.json")
    origins=read(MAPS/"sources.json")
    goals=defaultdict(list)
    for pool in achieved.values():
        for row in pool:
            tid=origins[row["task_id"]]["task"]
            goals[tid].append(row)
    ids=sorted(native)
    ordinal={tid:i for i,tid in enumerate(ids)}
    course.register(OUT/"data-registration.json",dict(source=digest(source),native=digest(FOLDER/"train.json"),achieved=inv["train"],
         generator=digest(Path(__file__)),parents=ids,shard_size=SHARD,states_per_ride=SAMPLES,
         selection="First source quartet per native geometry. Replay all four command tapes for original goal plus independently frozen achieved goals. Keep complete native episodes only; a tape that runs out before terminal is excluded. Sample first and last command plus up to ten uniform interior positions, before observing each chosen action."))
    groups={}
    with source.open(encoding="utf-8") as file:
        for line in file:
            g=json.loads(line)
            if g["task"] in native and g["task"] not in groups:
                groups[g["task"]]=g
    assert len(groups)==len(ids)==960
    shards=[]
    for offset in range(0,len(ids),SHARD):
        index=offset//SHARD
        chunk=[]
        count=Counter()
        receipts=[]
        for tid in ids[offset:offset+SHARD]:
            orig=native[tid]
            assert "train" in orig["name"]
            for j,r in enumerate(groups[tid]["rides"]):
                walk=course.CourseRide(orig)
                hits={}
                for t,a in enumerate(r["commands"],1):
                    walk.step(int(a))
                    hits.setdefault(walk.env.position,t)
                assert walk.record()==r
                count["verified_archive_commands"]+=r["steps"]
                for aug,row in [(0,orig),*((1,q) for q in goals[tid])]:
                    tag="achieved" if aug else "original"
                    if aug:
                        goal=course.locate(row["grid"],"B")
                        if goal not in hits and r["success"]:
                            count["truncated_excluded"]+=1
                            continue
                        n=hits.get(goal,r["steps"])
                    else:
                        n=r["steps"]
                    retained,rr=examples(row,r,n,f"E103-MC/{row['task_id']}/{j}")
                    if aug:
                        assert rr["success"]==(goal in hits)
                    else:
                        assert rr==r
                    G=rr["actual_return"]
                    count[tag+"_rides"]+=1
                    count[tag+"_commands"]+=n
                    count[tag+"_wins"]+=int(rr["success"])
                    count[tag+"_states"]+=len(retained)
                    receipts.append((row["task_id"],tid,groups[tid]["group"],j,n,rr["status"],G))
                    chunk.extend((*item,G,aug,ordinal[tid]) for item in retained)
        shards.append(save_shard(index,chunk,count,receipts))
        if index%5==4:
            print("return data geometries",offset+SHARD,flush=True)
    totals=sum((Counter(s["counts"]) for s in shards),Counter())
    assert totals["original_rides"]==3840 and totals["original_wins"]==inv["totals"]["wins"]
    assert totals["original_commands"]==inv["totals"]["commands"]
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),shards=shards,totals=totals,
                    hidden_stocks_in_policy_input=False))
    print("MC data",dict(totals),flush=True)


if __name__=="__main__":
    main()
