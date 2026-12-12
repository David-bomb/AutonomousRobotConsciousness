"""Проверить второе пополнение исходного банка и пары взаимно выполнимых направлений."""
from collections import Counter
from pathlib import Path

from expanded_elite_data import OUT as BASE
from frontier_data import FOLDER, shape
from leader_reexplore import OUT as NEW
from protocol import HERE, course, digest, read
from repeated_ride_data import CHUNK, write_shard
from reverse_own_traces import OPPOSITE, OUT as BACK, reversed_row

OUT=HERE/"iterated-native"


def register():
    spec=dict(driver=digest(Path(__file__)),packer=digest(HERE/"repeated_ride_data.py"),
              previous=digest(BASE/"data.json"),acquisition=digest(NEW/"registration.json"),
              reverse=digest(BACK/"registration.json"),train=digest(FOLDER/"train.json"),
              expansion="Preserve exactly the first 573 original successful maps and tapes. Add every newly finished original map from re-exploration by the two frozen leaders when >=25 new maps cover >=4 families. No replacement of existing evidence.",
              direction="On a formerly successful parent where physical reversal worked, invert that real reverse ride again from the native original A and require the same command count, every move to travel, and a real second native finish. Keep only the resulting matched forward/reverse pairs. Require >=100 such parents across >=4 families and >=30 reverse tasks missed by the greedy leader for the direction comparison.",
              exclusion="Only original training geometry; the 40 held, stage100, and dev100 geometries excluded. Recompute real terminal rewards with the actual A/B orientation and initial stocks.")
    course.register(OUT/"data-registration.json",spec)
    return spec


def forward_twin(row,reverse):
    source=reverse["actual_reverse"]
    assert source["success"] and source["bumps"]==0 and source["steps"]>0
    cmds=[OPPOSITE[int(a)] for a in reversed(source["commands"])]
    env=course.CourseRide(row)
    for j,a in enumerate(cmds,1):
        pos=env.view().position
        _,end=env.step(a)
        if env.view().position==pos or end!=(j==len(cmds)):
            return None
    record=env.record()
    return record if record["success"] else None


def main():
    register()
    acquired=read(NEW/"complete.json")
    reverse=read(BACK/"result.json")
    old_meta=read(BASE/"banks.json")
    old=old_meta["old"]+old_meta["added"]
    native={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    additional=acquired["additional_native"]
    added=sorted(additional)
    assert len(set(old))==573 and set(old).isdisjoint(added)
    assert len(old)+len(added)==acquired["union_with_previous"]
    groups={}
    expand=len(added)>=25 and len({native[t]["family"] for t in added})>=4
    if expand:
        groups["added"]=(native,{t:[additional[t]["native"]] for t in added},added)
    fwd={}
    bwd={}
    swapped={}
    missed=0
    if reverse["eligible"]:
        for tid,tag in sorted(reverse["examples"].items()):
            path=BACK/"cases"/(tid+".json")
            assert tag["tape"]==digest(path) and tid in old
            d=read(path)
            row=native[tid]
            r=forward_twin(row,d)
            if r is None:
                continue
            back=reversed_row(row)
            assert back["task_id"]==d["reverse_id"] and r["steps"]==d["actual_reverse"]["steps"]
            fwd[tid]=[r]
            bwd[tid]=[d["actual_reverse"]]
            swapped[tid]=back
            missed+=not d["greedy_reverse"]["success"]
    twin_ok=len(fwd)>=100 and missed>=30 and len({native[t]["family"] for t in fwd})>=4
    if twin_ok:
        groups["paired-forward"]=(native,fwd,sorted(fwd))
        groups["paired-reverse"]=(swapped,bwd,sorted(bwd))
    planned=dict(old=old,added=added if expand else [],pairs=sorted(fwd) if twin_ok else [],new_available=len(added),
                 verified_source=acquired["union_with_previous"],possible_twins=len(fwd),missed_twins=missed,
                 expansion_eligible=expand,twins_eligible=twin_ok,reverse=digest(BACK/"result.json"),acquired=digest(NEW/"complete.json"))
    course.register(OUT/"banks.json",planned)
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    material={}
    for name,(rows,wins,ids) in groups.items():
        shards=[]
        for i in range(0,len(ids),CHUNK):
            if (HERE/"verified-target.json").exists(): return
            batch=ids[i:i+CHUNK]
            path=OUT/name/f"{i//CHUNK:03d}.npz"
            receipt=path.with_suffix(".json")
            assert all(wins[t][0]["name"]==rows[t]["name"] and wins[t][0]["success"] for t in batch)
            if not receipt.exists():
                course.register(receipt,write_shard(path,batch,rows,wins,excluded))
            entry=read(receipt)
            assert entry["ids"]==batch and entry["sha"]==digest(path)
            assert entry["lengths"]==[wins[t][0]["steps"] for t in batch]
            shards.append(entry)
        material[name]=dict(shards=shards,parents=len(ids),states=sum(s["states"] for s in shards),
                            families=Counter(native[t]["family"] for t in ids))
    if twin_ok:
        assert material["paired-forward"]["states"]==material["paired-reverse"]["states"]
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),banks=digest(OUT/"banks.json"),groups=material))
    print("New maps",len(added),expand,"physically matched two-way maps",len(fwd),missed,twin_ok,
          {k:(v["parents"],v["states"]) for k,v in material.items()},flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
