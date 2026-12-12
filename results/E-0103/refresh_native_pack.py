"""Подготовить только новые или существенно укороченные учебные поездки."""
from pathlib import Path

from frontier_data import FOLDER, shape
from refresh_native_inventory import OUT
from repeated_ride_data import CHUNK, write_shard
from protocol import HERE, course, digest, read


def main():
    inv=read(OUT/"result.json")
    assert inv["shorter_eligible"] and inv["expansion_eligible"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    ids=sorted(inv["shortened"]+inv["new"])
    assert len(set(ids))==len(ids)==147
    spec=dict(driver=digest(Path(__file__)),packer=digest(HERE/"repeated_ride_data.py"),inventory=digest(OUT/"result.json"),
              design="Keep the established encoder arrays of all 655 original successful starts. Pack only 122 shorter original successes and 25 newly solved original starts. Physically reproduce each individual action in all eight orientations with the unchanged native initial stocks and public observation.")
    course.register(OUT/"pack-registration.json",spec)
    wins={t:[inv["best"][t]["record"]] for t in ids}
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    shards=[]
    for i in range(0,len(ids),CHUNK):
        if (HERE/"verified-target.json").exists(): return
        group=ids[i:i+CHUNK]
        path=OUT/"shards"/f"{i//CHUNK:03d}.npz"
        receipt=path.with_suffix(".json")
        if not receipt.exists(): course.register(receipt,write_shard(path,group,tasks,wins,excluded))
        meta=read(receipt)
        assert meta["ids"]==group and meta["sha"]==digest(path) and meta["lengths"]==[wins[t][0]["steps"] for t in group]
        shards.append(meta)
    course.register(OUT/"data.json",dict(registration=digest(OUT/"pack-registration.json"),states=sum(m["states"] for m in shards),
                    parents=len(ids),rides=8*len(ids),shards=shards))
    print("New and shorter physically replayed routes",len(ids),sum(m["states"] for m in shards),flush=True)


if __name__=="__main__": main()
