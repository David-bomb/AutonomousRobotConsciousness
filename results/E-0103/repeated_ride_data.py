"""Подготовить одну и несколько собственных удачных поездок на идентичных исходных картах."""
from collections import Counter
from pathlib import Path
import random

import numpy as np

from frontier_data import FOLDER, shape
from leader_frontier import ACTOR, OUT as SOURCE
from policy_impl import SIDE, encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed

OUT = HERE / "repeated-rides"
CHUNK = 8
CAP = 4


def register():
    check = read(SOURCE / "calibration-result.json")
    spec = dict(driver=digest(Path(__file__)), calibration=digest(SOURCE/"calibration-result.json"),
                bank=digest(FOLDER/"train.json"), donor=digest(ACTOR/"weights.pt"), cap=CAP,
                design="Same 960 native train starts, 1 greedy and 8 independent stochastic leader rollouts per start. On every map with a native finish, the control uses its shortest observed winning sequence. The second arm also uses up to three distinct winning command sequences drawn without replacement from the remaining successes. Deterministic map-specific draw. Eight physical orientations of every selected sequence. Each map has equal conditional weight within its family in both arms irrespective of its number of recorded successes.")
    course.register(OUT/"data-registration.json",spec)
    return check


def select(tasks, check):
    collection = {}
    source_count = unique_count = 0
    for tid, tag in sorted(check["labels"].items()):
        path = SOURCE / "calibration" / (tid+".json")
        assert tag["tape"] == digest(path)
        data = read(path)
        wins = [r for r in [data["greedy"],*data["sampled"]] if r["success"]]
        if not wins:
            continue
        unique = {r["commands"]:r for r in wins}
        assert all(r["name"] == tasks[tid]["name"] for r in wins)
        ordered = sorted(unique, key=lambda x:(len(x),x))
        rng = random.Random("E103-more-rides/"+tid)
        chosen = [ordered[0], *rng.sample(ordered[1:], min(CAP-1,len(ordered)-1))]
        collection[tid] = [unique[t] for t in chosen]
        source_count += len(wins)
        unique_count += len(unique)
    assert len(collection)==check["totals"]["greedy"]+check["totals"]["recoverable"]
    assert source_count==check["totals"]["greedy"]+check["totals"]["sampled_wins"]
    return collection,source_count,unique_count


def write_shard(path, ids, tasks, wins, excluded):
    n = 8*sum(r["steps"] for tid in ids for r in wins[tid])
    arrays = dict(packed_grid=np.empty((n,SIDE,SIDE//2),np.uint8),geometry=np.empty((n,6),np.int16),
                  local=np.empty((n,83),np.float32),action=np.empty(n,np.uint8),reward=np.empty(n,np.float32))
    lengths = []
    k = 0
    for tid in ids:
        source = tasks[tid]
        assert "train" in source["name"] and source["geometry"] not in excluded
        for r in wins[tid]:
            lengths.append(r["steps"])
            for ori in range(8):
                mirror,turns = divmod(ori,4)
                row = transformed(source,turns,bool(mirror))
                assert shape(row["grid"])==source["geometry"]
                env=course.CourseRide(row)
                mapping=action_map(turns,bool(mirror))
                for j,move in enumerate(r["commands"],1):
                    grid,geo,local=encode(env.view())
                    canvas=np.zeros((SIDE,SIDE),np.uint8)
                    canvas[:grid.shape[0],:grid.shape[1]]=grid
                    arrays["packed_grid"][k]=canvas[:,::2] | (canvas[:,1::2]<<4)
                    arrays["geometry"][k]=geo
                    arrays["local"][k]=local
                    a=mapping[int(move)]
                    arrays["action"][k],arrays["reward"][k]=a,r["actual_return"]
                    k+=1
                    assert env.step(a)[1]==(j==r["steps"])
                actual=env.record()
                assert all(actual[key]==r[key] for key in ("status","actual_return","steps","shortest","bumps","refuels","repairs"))
    assert k==n and n==8*sum(lengths)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file,**arrays)
    tmp.replace(path)
    return dict(ids=ids,per_parent=[len(wins[t]) for t in ids],lengths=lengths,states=n,sha=digest(path))


def main():
    check=register()
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    wins,raw,unique=select(tasks,check)
    ids=sorted(wins)
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    shards=[]
    counts=Counter()
    for i in range(0,len(ids),CHUNK):
        if (HERE/"verified-target.json").exists():
            return
        group=ids[i:i+CHUNK]
        path=OUT/"shards"/f"{i//CHUNK:03d}.npz"
        receipt=path.with_suffix(".json")
        if not receipt.exists():
            course.register(receipt,write_shard(path,group,tasks,wins,excluded))
        entry=read(receipt)
        assert digest(path)==entry["sha"] and entry["ids"]==group
        assert entry["lengths"]==[r["steps"] for t in group for r in wins[t]]
        shards.append(entry)
        counts.update(states=entry["states"],parents=len(group),native_routes=len(entry["lengths"]),
                      rotated_rides=8*len(entry["lengths"]),map_with_alternates=sum(n>1 for n in entry["per_parent"]),
                      control_states=8*sum(wins[t][0]["steps"] for t in group))
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),all_wins=raw,
                    distinct_native_routes=unique,counts=counts,shards=shards,
                    selected={t:[r["commands"] for r in wins[t]] for t in ids}))
    print("Repeated native successes",raw,unique,dict(counts),flush=True)


if __name__=="__main__":
    main()
