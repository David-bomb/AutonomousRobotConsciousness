"""Подготовить только собственные финишировавшие поездки к 140 парам сервисных целей."""
from pathlib import Path
from frontier_data import FOLDER,shape
from protocol import HERE,course,digest,read
from repeated_ride_data import CHUNK,write_shard
from service_achieved_goals import OUT as TRIPS
from service_goal_holdout import OUT as BANK

OUT=HERE/"service-positive-preparation"


def main():
    pairs=read(BANK/"pairs.json")
    first=read(BANK/"first-budget.json")["points"]
    assert pairs["eligible"] and all(r["dev"]<34 for r in first.values())
    inv=read(TRIPS/"inventory.json")
    spec=dict(code=digest(Path(__file__)),bank=digest(BANK/"pairs.json"),source=digest(TRIPS/"inventory.json"),
              first=digest(BANK/"first-budget.json"),packer=digest(HERE/"repeated_ride_data.py"),
              design="The early online-only service treatments all fell below donor34. Test the existing successful preparation mechanism with the exact same 140 physical target pairs. Use only actions already executed by online34, its sampled trajectories, or the real native 680-archive. Both members have a real reward-bearing trajectory; the held bank and its solver-generated witnesses supply zero preparation states. Recheck all steps in eight orientations in the standard simulator and retain the original native parent ID of every pair.")
    course.register(OUT/"data-registration.json",spec)
    allowed={r["task_id"]:r for group in read(BANK/"train.json").values() for r in group}
    tasks={}
    wins={}
    parents={}
    for tid,entries in pairs["train_pairs"].items():
        file=TRIPS/"train"/(tid+".json")
        assert digest(file)==inv["cases"]["train"][tid]
        source=read(file)["pairs"]
        assert len(source)==len(entries)
        parents[tid]=[]
        for pair,ids in zip(source,entries,strict=True):
            for band,k in ids.items():
                item=pair[band]
                assert item["task"]==allowed[k] and item["record"]["success"] and k not in tasks
                tasks[k]=item["task"]
                wins[k]=[item["record"]]
            parents[tid].append(ids)
    assert set(tasks)==set(allowed) and len(tasks)==280 and len(parents)==78
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    keys=sorted(tasks)
    shards=[]
    for i in range(0,len(keys),CHUNK):
        if (HERE/"verified-target.json").exists(): return
        group=keys[i:i+CHUNK]
        path=OUT/"shards"/f"{i//CHUNK:03d}.npz"
        receipt=path.with_suffix(".json")
        if not receipt.exists(): course.register(receipt,write_shard(path,group,tasks,wins,excluded))
        entry=read(receipt)
        assert entry["sha"]==digest(path) and entry["ids"]==group and entry["lengths"]==[wins[k][0]["steps"] for k in group]
        shards.append(entry)
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),states=sum(r["states"] for r in shards),
                    ids=keys,parents=parents,shards=shards))
    print("Physical service-positive states",sum(r["states"] for r in shards),flush=True)


if __name__=="__main__":
    main()
