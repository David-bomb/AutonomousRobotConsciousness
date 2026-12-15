"""Подготовить реальные финиши на достигнутых целях для продолжения тёплой ветви."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from achieved_inventory import OUT as MAPS, SOURCE
from achieved_returns import OUT as ORDINARY
from elite_data import OUT as BASE
from frontier_data import FOLDER, shape
from native_success_inventory import OUT as ARCHIVE
from policy_impl import SIDE, encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed

OUT=HERE/"achieved-elite"
CHUNK=32


def main():
    if (HERE/"verified-target.json").exists():
        return
    data=read(ORDINARY/"data.json")
    maps={r["task_id"]:r for pool in read(MAPS/"train.json").values() for r in pool}
    sources=read(MAPS/"sources.json")
    native={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    selected={}
    total_wins=0
    for i,chunk in enumerate(data["shards"]):
        manifest=ORDINARY/"shards"/f"{i:02d}.json"
        assert digest(manifest)==chunk["manifest"]
        for tid,parent,group,j,n,status,G in read(manifest)["rides"]:
            if tid not in maps or status!="SUCCESS":
                continue
            total_wins+=1
            assert .85-1e-8<=G<=1 and sources[tid]["task"]==parent
            entry=(n,group,j,parent,G)
            if tid not in selected or entry[:3]<selected[tid][:3]:
                selected[tid]=entry
    assert set(selected)==set(maps) and total_wins==data["totals"]["achieved_wins"]
    keys=sorted(selected)
    needed={s[1] for s in selected.values()}
    source=HERE/"runs"/SOURCE/"groups.jsonl"
    assert digest(source)==read(MAPS/"inventory-registration.json")["tape"]
    groups={}
    with source.open(encoding="utf-8") as file:
        for line in file:
            g=json.loads(line)
            if g["group"] in needed:
                groups[g["group"]]=g
    assert set(groups)==needed
    parents={s[3] for s in selected.values()}
    old=set(read(ARCHIVE/"success-inventory.json")["best"])
    info=dict(bank=digest(MAPS/"train.json"),prior_replay=digest(ORDINARY/"data.json"),source=digest(source),
              original=digest(BASE/"data.json"),tasks=keys,native_parents=len(parents),additional_geometry=len(parents-old),
              union_geometry=len(old|parents),wins=total_wins,per_task="shortest actually observed winning tape, ties by group and ride index",
              altered_goal="Only original B was relocated to a previously reached ordinary floor cell; preserve actual A, walls, services and stocks. Data come from replay under the new B.",
              code=digest(Path(__file__)))
    course.register(OUT/"data-registration.json",info)
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    shards=[]
    counts=Counter()
    for offset in range(0,len(keys),CHUNK):
        if (HERE/"verified-target.json").exists():
            return
        tids=keys[offset:offset+CHUNK]
        path=OUT/"data"/f"{offset//CHUNK:02d}.npz"
        path.parent.mkdir(parents=True,exist_ok=True)
        receipt=path.with_suffix(".json")
        if receipt.exists():
            entry=read(receipt)
            assert entry["sha"]==digest(path) and entry["ids"]==tids
        else:
            arrays={k:[] for k in ("packed_grid","geometry","local","action","orientation","task","reward")}
            for idx,tid in enumerate(tids,offset):
                row=maps[tid]
                n,g,j,parent,G=selected[tid]
                assert groups[g]["task"]==parent
                tape=groups[g]["rides"][j]["commands"][:n]
                assert len(tape)==n and row["fuel"]==native[parent]["fuel"] and row["health"]==native[parent]["health"]
                for ori in range(8):
                    mirror,turns=divmod(ori,4)
                    variant=transformed(row,turns,bool(mirror))
                    assert shape(variant["grid"])==native[parent]["geometry"] and native[parent]["geometry"] not in excluded
                    mapping=action_map(turns,bool(mirror))
                    env=course.CourseRide(variant)
                    for t,old_a in enumerate(tape,1):
                        grid,geo,local=encode(env.view())
                        canvas=np.zeros((SIDE,SIDE),dtype=np.uint8)
                        canvas[:grid.shape[0],:grid.shape[1]]=grid
                        packed=canvas[:,::2]|(canvas[:,1::2]<<4)
                        a=mapping[int(old_a)]
                        for k,v in zip(arrays,(packed,geo,local,a,ori,idx,G),strict=True):
                            arrays[k].append(v)
                        assert env.step(a)[1]==(t==n)
                    actual=env.record()
                    assert actual["status"]=="SUCCESS" and actual["steps"]==n and actual["actual_return"]==G
            packed={k:np.asarray(v,dtype=t) for (k,v),t in zip(arrays.items(),(np.uint8,np.int16,np.float32,np.uint8,np.uint8,np.int16,np.float32),strict=True)}
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as file:
                np.savez_compressed(file,**packed)
            tmp.replace(path)
            entry=dict(ids=tids,sha=digest(path),states=len(packed["action"]),rides=8*len(tids))
            course.register(receipt,entry)
        shards.append(entry)
        counts.update(states=entry["states"],rides=entry["rides"])
    assert counts["states"]==8*sum(s[0] for s in selected.values())
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),shards=shards,totals=counts))
    print("Achieved elite: tasks",len(keys),"parent geometries",len(parents),"new",len(parents-old),"physical replays",dict(counts),flush=True)


if __name__=="__main__":
    main()
