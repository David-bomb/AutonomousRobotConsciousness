"""Подготовить дополнительные достигнутые цели без копирования исходного банка."""
from pathlib import Path

from achieved_goal_diversity import OUT
from frontier_data import FOLDER, shape
from protocol import HERE, course, digest, read
from repeated_ride_data import CHUNK, write_shard


def main():
    inv=read(OUT/"inventory.json")
    assert inv["eligible"]
    spec=dict(driver=digest(Path(__file__)),inventory=digest(OUT/"inventory.json"),packer=digest(HERE/"repeated_ride_data.py"),
              design="Physically replay every accepted new endpoint in eight orientations with original stocks. Store its true before-action BlindView, command and terminal reward; retain the exact ID of the old distance stratum and of its native parent. Reuse earlier encoded data for all 1865 original goals.")
    course.register(OUT/"pack-registration.json",spec)
    tasks={}
    wins={}
    groups={}
    parents={}
    for tid,sha in sorted(inv["cases"].items()):
        file=OUT/"cases"/(tid+".json")
        assert digest(file)==sha
        for sid,m in read(file)["matches"].items():
            groups[sid]=[]
            parents[sid]=tid
            for e in m["extra"]:
                row=e["task"]
                k=row["task_id"]
                assert k not in tasks and row["feasible_length"]==e["record"]["shortest"]==m["length"]
                tasks[k]=row
                wins[k]=[e["record"]]
                groups[sid].append(k)
    ids=sorted(tasks)
    assert len(ids)==inv["counts"]["extras"] and len(groups)==inv["counts"]["strata"]
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    shards=[]
    for i in range(0,len(ids),CHUNK):
        if (HERE/"verified-target.json").exists(): return
        selected=ids[i:i+CHUNK]
        path=OUT/"shards"/f"{i//CHUNK:03d}.npz"
        receipt=path.with_suffix(".json")
        if not receipt.exists(): course.register(receipt,write_shard(path,selected,tasks,wins,excluded))
        meta=read(receipt)
        assert meta["sha"]==digest(path) and meta["ids"]==selected and meta["lengths"]==[wins[k][0]["steps"] for k in selected]
        shards.append(meta)
    course.register(OUT/"data.json",dict(registration=digest(OUT/"pack-registration.json"),states=sum(m["states"] for m in shards),
                    shards=shards,parents=parents,options=groups,ids=ids))
    print("New matched hindsight goals and physical inputs",len(ids),sum(m["states"] for m in shards),flush=True)


if __name__=="__main__": main()
