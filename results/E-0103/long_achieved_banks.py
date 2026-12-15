"""Заморозить парные учебные цели и их отдельную проверку на отложенных геометриях."""
from collections import Counter
from pathlib import Path
import torch

from frontier_data import FOLDER, shape
from leader_frontier import ACTOR
from long_achieved_data import OUT, paired
from orientation_exploration import collect
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from teacher_fork_probe import drive


def main():
    torch.set_num_threads(1)
    inventory=read(OUT/"inventory.json")
    assert inventory["eligible"]
    train={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    held={r["task_id"]:r for r in read(FOLDER/"probe.json")["native"]}
    train_shapes={r["geometry"] for r in train.values()}
    probe_shapes={r["geometry"] for r in held.values()}
    fixed={shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    assert len(train)==960 and len(held)==40 and train_shapes.isdisjoint(probe_shapes|fixed) and probe_shapes.isdisjoint(fixed)
    weight=ACTOR/"weights.pt"
    spec=dict(code=digest(Path(__file__)),inventory=digest(OUT/"inventory.json"),held=digest(FOLDER/"probe.json"),weights=digest(weight),
              design="Keep all matched near/far pairs on the 442 released training parents. Independently collect one greedy and eight stochastic trajectories from the frozen online28 on every one of the 40 held training geometries only for curriculum assessment. Apply the same prefix rule and retain every eligible pair, publish denominator and all omissions. The frozen held tasks and all their trajectories are excluded from updates.")
    course.register(OUT/"banks-registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["state"])
    pools={}
    paired_ids={}
    held_stats=Counter()
    for tag,parents in (("train",inventory["cases"]),("probe",held)):
        banks={"near":[],"far":[]}
        pair_ids={}
        for tid in sorted(parents):
            if (HERE/"verified-target.json").exists(): return
            if tag=="train":
                path=OUT/"cases"/(tid+".json")
                assert digest(path)==inventory["cases"][tid]
                pair=read(path)["pair"]
                parent=train[tid]
            else:
                parent=held[tid]
                file=OUT/"held"/(tid+".json")
                if not file.exists():
                    _,greedy=drive(net,course.CourseRide(parent),{})
                    sampled=collect(net,parent,[f"E103-long-held/{tid}/{i}" for i in range(8)])
                    records=[greedy,*sampled]
                    course.register(file,dict(task=tid,records=records,pair=paired(parent,records)))
                d=read(file)
                assert len(d["records"])==9 and d["task"]==tid
                held_stats.update(parents=1,commands=sum(r["steps"] for r in d["records"]),rides=9)
                pair=d["pair"]
                if pair is None: continue
            assert pair is not None
            pair_ids[tid]={}
            for band in banks:
                row=pair[band]["task"]
                assert shape(row["grid"])==parent["geometry"] and row["fuel"]==parent["fuel"] and row["health"]==parent["health"]
                assert row["name"].startswith(parent["name"]) and pair[band]["record"]["success"]
                banks[band].append(row)
                pair_ids[tid][band]=row["task_id"]
        all_ids=[r["task_id"] for rows in banks.values() for r in rows]
        assert len(set(all_ids))==2*len(pair_ids) and len(pair_ids)>0
        course.register(OUT/(tag+".json"),banks)
        paired_ids[tag]=pair_ids
        pools[tag]=set(all_ids)
    assert pools["train"].isdisjoint(pools["probe"])
    course.register(OUT/"pairs.json",dict(train=paired_ids["train"],probe=paired_ids["probe"],held_collection=held_stats,
                    training_bank=digest(OUT/"train.json"),probe_bank=digest(OUT/"probe.json")))
    print("Achieved distance training pairs",len(paired_ids["train"]),"held pairs",len(paired_ids["probe"]),dict(held_stats),flush=True)


if __name__=="__main__":
    main()
