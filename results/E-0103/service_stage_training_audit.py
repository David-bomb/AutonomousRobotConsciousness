"""Сопоставить результаты первого донора на полных учебных заданиях и этапе E-0095."""
import json
from pathlib import Path
import torch

from protocol import HERE, SEED, course, digest, read
from service_stage_data import OUT, bank
from service_stage_metrics import branch_report
from retry_candidates import rides
from train_policy_drift import network

DEST=OUT/"training-audit"


def sources():
    screen=read(OUT/"screen.json")
    yield "start",HERE/read(OUT/"design.json")["donors"]["side39"],None
    for arm,points in screen["arms"].items():
        for point in points[1:]:
            yield f'{arm}-{point["config"]["budget"]}',HERE/point["folder"],point


def shown(folder,point):
    if point is None:
        return set()
    seen=set()
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as file:
        for i in range(point["training"]["groups"]):
            g=json.loads(next(file))
            assert g["group"]==i+1
            seen.add(g["task"])
    assert g["commands"]==point["commands"] and len(seen)==point["training"]["starts"]
    return seen


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    pool=bank()
    ids=read(OUT/"data.json")["nested"]
    rows={x["task_id"]:x for stage in ("4","5") for x in pool[stage]}
    assert len(rows)==340
    tasks=[rows[k] for stage in ("4","5") for k in ids[stage]]
    held=[x for x in course.bank("stage") if x["stage"] in (4,5)]
    assert not {x["name"] for x in tasks}&{x["name"] for x in held}
    DEST.mkdir(exist_ok=True)
    spec=dict(screen=digest(OUT/"screen.json"),code=digest(Path(__file__)),device="cpu",seed=SEED,
              data=digest(OUT/"data.json"),bank=digest(HERE/"train-pools.json"),greedy=True,select=False)
    course.register(DEST/"registration.json",spec)
    summary={}
    for name,folder,point in sources():
        s=read(folder/"summary.json")
        assert s["weights"]==digest(folder/"weights.pt")
        seen=shown(folder,point)
        path=DEST/(name+".json")
        if not path.exists():
            net=network(folder/"weights.pt")
            records=[]
            for i in range(0,len(tasks),24):
                records.extend(rides(net,tasks[i:i+24],0.,SEED))
            course.register(path,dict(weights=s["weights"],source=folder.relative_to(HERE).as_posix(),records=records))
        entry=read(path)
        assert entry["weights"]==s["weights"]
        for x,t in zip(tasks,entry["records"],strict=True):
            assert t["name"]==x["name"] and t["shortest"]==x["feasible_length"]
        records={t["name"]:t for t in entry["records"]+read(folder/"stage/rides.json")}
        assert len(records)==440
        sets={"stage":held,"bank":tasks,"shown":[x for x in tasks if x["task_id"] in seen],
              "other":[x for x in tasks if x["task_id"] not in seen],"first20":tasks[:20]}
        stats={}
        for tag,group in sets.items():
            stats[tag]={k:branch_report([x for x in group if fn(x)],records) for k,fn in {
                "must":lambda x:x["stage"]==4 and x["required"],
                "skip":lambda x:x["stage"]==4 and not x["required"],
                "both":lambda x:x["stage"]==5 and len(x["required"])==2,
                "one":lambda x:x["stage"]==5 and len(x["required"])==1}.items()}
        assert sum(g.get("qualified",0) for g in stats["stage"].values())==sum(s["skills"][3:5])
        summary[name]=dict(weights=s["weights"],tape=digest(path),dev=s["dev"],groups=stats)
        print(name,[[x.get("qualified",0) for x in stats[tag].values()] for tag in ("bank","stage")],flush=True)
    course.register(DEST/"report.json",dict(registration=digest(DEST/"registration.json"),points=summary))


if __name__=="__main__":
    main()
