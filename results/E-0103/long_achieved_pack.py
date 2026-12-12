"""Закодировать физически проверенные пары достигнутых финишей и их восемь ориентаций."""
from pathlib import Path
from frontier_data import FOLDER, shape
from long_achieved_data import OUT as BANK
from protocol import HERE, course, digest, read
from repeated_ride_data import CHUNK, write_shard

OUT=HERE/"long-achieved-preparation"


def main():
    stats=read(BANK/"baseline-results.json")
    assert stats["prepare"]
    inventory=read(BANK/"inventory.json")
    ids=sorted(inventory["cases"])
    spec=dict(code=digest(Path(__file__)),inventory=digest(BANK/"inventory.json"),baselines=digest(BANK/"baseline-results.json"),
              encoder=digest(HERE/"repeated_ride_data.py"),pairs=digest(BANK/"pairs.json"),parents=ids,
              design="Same 442 original training parents in each arm. Physically replay both independently verified prefix targets in all eight orientations. Shard ids are original parent ids, separate near and far collections. Actual before-command input and native terminal reward for that specific reached goal. Held pairs only for evaluation.")
    course.register(OUT/"data-registration.json",spec)
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    total={}
    for band in ("near","far"):
        dest=OUT/band
        shards=[]
        for i in range(0,len(ids),CHUNK):
            if (HERE/"verified-target.json").exists(): return
            group=ids[i:i+CHUNK]
            rows={}
            wins={}
            for tid in group:
                src=BANK/"cases"/(tid+".json")
                assert digest(src)==inventory["cases"][tid]
                data=read(src)["pair"][band]
                rows[tid]=data["task"]
                wins[tid]=[data["record"]]
            path=dest/"shards"/f"{i//CHUNK:03d}.npz"
            receipt=path.with_suffix(".json")
            if not receipt.exists(): course.register(receipt,write_shard(path,group,rows,wins,excluded))
            r=read(receipt)
            assert r["ids"]==group and r["sha"]==digest(path) and r["lengths"]==[wins[t][0]["steps"] for t in group]
            shards.append(r)
        total[band]=sum(r["states"] for r in shards)
        course.register(dest/"data.json",dict(registration=digest(OUT/"data-registration.json"),selected=ids,
                         counts=dict(states=total[band],parents=len(ids),rides=8*len(ids)),shards=shards))
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),counts=total,
                    near=digest(OUT/"near/data.json"),far=digest(OUT/"far/data.json")))
    print("Physical near and far input states",total,flush=True)


if __name__=="__main__":
    main()
