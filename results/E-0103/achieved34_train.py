"""Измерить, какие исходные учебные карты дали перенос с онлайн-28 на онлайн-34."""
from collections import Counter, defaultdict
from pathlib import Path
import torch

from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from leader_frontier import OUT as OLD
from orientation_exploration import collect
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from teacher_fork_probe import drive

OUT=HERE/"achieved34-train"


def main():
    torch.set_num_threads(1)
    weights=PARENT/"weights.pt"
    cert=read(PARENT/"dev-native-cpu-replay.json")
    assert cert["dev"]==34 and cert["weights"]==digest(weights) and cert["all_records_equal"]
    table=read(OLD/"calibration-result.json")
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    assert len(tasks)==960 and tasks.keys()==table["labels"].keys()
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),weights=cert["weights"],
        old=digest(OLD/"calibration-result.json"),greedy=1,sampled=8,T=.25,
        design="On all 960 native training starts use the online34 and the same eight per-start random streams as the online28 calibration. Keep full physical origins and finishes and all nine raw action tapes. Count newly learned and forgotten greedy maps and changes in nine-ride success coverage, by family. A following training experiment may reuse only own checked wins."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    totals=Counter()
    families=defaultdict(Counter)
    labels={}
    for tid,row in sorted(tasks.items()):
        if (HERE/"verified-target.json").exists(): return
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            _,greedy=drive(net,course.CourseRide(row),{})
            sampled=collect(net,row,[f"E103-family28-cal/{tid}/{i}" for i in range(8)])
            course.register(path,dict(task=tid,greedy=greedy,sampled=sampled))
        pair=read(path)
        assert len(pair["sampled"])==8 and pair["task"]==tid and "train" in row["name"]
        assert all(r["name"]==row["name"] and r["steps"]==len(r["commands"]) for r in [pair["greedy"],*pair["sampled"]])
        old=table["labels"][tid]
        g=bool(pair["greedy"]["success"])
        w=sum(r["success"] for r in pair["sampled"])
        any_old=old["kind"]!="no-finish"
        greedy_old=old["kind"]=="greedy-finish"
        any_new=g or w>0
        labels[tid]=dict(family=row["family"],greedy=g,sampled_wins=w,tape=digest(path))
        for c in (totals,families[row["family"]]):
            c.update(maps=1,greedy=g,old_greedy=greedy_old,gained=int(g and not greedy_old),lost=int(greedy_old and not g),
                     coverage=any_new,old_coverage=any_old,new_coverage=int(any_new and not any_old),lost_coverage=int(any_old and not any_new),
                     sampled_wins=w,sampled_commands=sum(r["steps"] for r in pair["sampled"]),greedy_commands=pair["greedy"]["steps"])
    assert totals["old_greedy"]==278 and totals["old_coverage"]==500
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,by_family=families,labels=labels))
    print("Native training transfer 28 -> 34",dict(totals),flush=True)


if __name__=="__main__":
    main()
