"""Определить области повторения исходных карт для нового онлайн-лидера до сравнения шести потерь."""
from collections import Counter, defaultdict
from pathlib import Path

import torch

from frontier_data import FOLDER
from orientation_exploration import collect
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from teacher_fork_probe import ACTOR, drive

OUT=HERE/"leader-family"


def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    weight=ACTOR/"weights.pt"
    proof=read(ACTOR/"dev-native-cpu-replay.json")
    assert proof["dev"]==28 and proof["weights"]==digest(weight) and len(tasks)==960
    spec=dict(code=digest(Path(__file__)),weights=digest(weight),bank=digest(FOLDER/"train.json"),greedy=1,sampled=8,T=.25,
        design="One native greedy plus eight independent native stochastic episodes on each of all 960 released original training starts, no rotation and no substitute goals. The actor is frozen for the whole calibration. Label recoverable only when greedy failed and at least one stochastic trial actually finished. Compare all six registered policy-gradient losses under a common donor and curriculum if >=40 such tasks span >=4 map families.",
        accounting="Calibration actions are additional train-data collection; do not include them in online gradient budgets.")
    course.register(OUT/"calibration-registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["state"])
    labels={}
    by_family=defaultdict(Counter)
    totals=Counter()
    for tid,row in sorted(tasks.items()):
        if (HERE/"verified-target.json").exists():
            return
        path=OUT/"calibration"/(tid+".json")
        if not path.exists():
            _,greedy=drive(net,course.CourseRide(row),{})
            sampled=collect(net,row,[f"E103-family28-cal/{tid}/{i}" for i in range(8)])
            course.register(path,dict(task=tid,greedy=greedy,sampled=sampled))
        d=read(path)
        assert d["task"]==tid and len(d["sampled"])==8 and all(r["name"]==row["name"] for r in [d["greedy"],*d["sampled"]])
        g=bool(d["greedy"]["success"])
        wins=sum(r["success"] for r in d["sampled"])
        kind="greedy-finish" if g else "recoverable" if wins else "no-finish"
        labels[tid]=dict(family=row["family"],kind=kind,sampled_wins=wins,tape=digest(path))
        for c in (totals,by_family[row["family"]]):
            c[kind]+=1
            c.update(tasks=1,greedy=int(g),sampled_wins=wins,mixed=int(0<wins<8),sampled_commands=sum(r["steps"] for r in d["sampled"]),greedy_commands=d["greedy"]["steps"])
    nfamilies=sum(c["recoverable"]>0 for c in by_family.values())
    gate=totals["recoverable"]>=40 and nfamilies>=4
    course.register(OUT/"calibration-result.json",dict(registration=digest(OUT/"calibration-registration.json"),labels=labels,totals=totals,
                    by_family=by_family,recoverable_families=nfamilies,eligible=gate))
    print("New GRPO native frontier",dict(totals),"families",nfamilies,"eligible",gate,flush=True)


if __name__=="__main__":
    main()
