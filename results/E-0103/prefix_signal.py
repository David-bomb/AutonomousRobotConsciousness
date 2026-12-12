"""Парное замороженное измерение сигнала от старта и от учебной развилки при одинаковых весах."""
from collections import Counter, defaultdict
from pathlib import Path
import random
from unittest.mock import patch

import torch

from frontier_data import FOLDER
from policy_impl import Navigator
from protocol import DONORS, HERE, course, digest, read
from retry_candidates import OUT as RETRY, rides

OUT=HERE/"prefix-course"
SAMPLES=8


def state_factory(native, prefix):
    def restore(row):
        env=native(row)
        for action in prefix:
            assert not env.step(int(action))[1]
        assert env.env.steps==len(prefix)
        return env
    return restore


def main():
    torch.set_num_threads(1)
    data=read(RETRY/"first-divergence.json")
    rows={r["task_id"]:r for pool in read(FOLDER/"train.json").values() for r in pool}
    original={}
    for filename,checksum in data["sources"].items():
        file=RETRY/"calibration"/filename
        assert digest(file)==checksum
        original.update({item["id"]:item["greedy"]["commands"] for item in read(file)})
    prefixes={}
    families=defaultdict(list)
    for case in data["cases"]:
        longest=max((x["index"] for x in case["successes"]),default=0)
        if longest<1:
            continue
        tid=case["task"]
        assert "train" in rows[tid]["name"]
        prefixes[tid]=original[tid][:longest]
        families[rows[tid]["family"]].append(tid)
    assert len(families)==10
    cases=[]
    for f,choices in sorted(families.items()):
        cases.extend(random.Random("E103-prefix/"+f).sample(sorted(choices),min(5,len(choices))))
    course.register(OUT/"prefixes.json",dict(train=digest(FOLDER/"train.json"),forks=digest(RETRY/"first-divergence.json"),
                                  nominal="longest shared prefix with any sampled success; never include differing move",prefixes=prefixes))
    course.register(OUT/"calibration-registration-v2.json",dict(tasks=cases,group=SAMPLES,temperature=.25,seed=103111,
         donors=digest(DONORS["grpo"]),source=digest(Path(__file__)),prefix_map=digest(OUT/"prefixes.json"),
         gate="require more mixed-return quartets after replayed prefixes than at original starts on paired fresh samples",
         device="CPU, frozen actor",unit="four independent rides, two groups per task"))
    net=Navigator()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cpu",weights_only=True)["state"])
    net.eval()
    native=course.CourseRide
    totals={k:Counter() for k in ("start","prefix")}
    for i,tid in enumerate(cases):
        file=OUT/"calibration"/(tid+".json")
        if not file.exists():
            result={}
            for tag,prefix in (("start",""),("prefix",prefixes[tid])):
                with patch.object(course,"CourseRide",state_factory(native,prefix)):
                    result[tag]=rides(net,[rows[tid]]*SAMPLES,.25,103111+i)
                assert all(r["commands"].startswith(prefix) for r in result[tag])
            course.register(file,dict(task=tid,seed=103111+i,prefix_commands=prefixes[tid],**result))
        entry=read(file)
        for tag,stats in totals.items():
            samples=entry[tag]
            assert len(samples)==SAMPLES and all(r["name"]==rows[tid]["name"] for r in samples)
            for j in (0,4):
                group=samples[j:j+4]
                wins=sum(r["status"]=="SUCCESS" for r in group)
                stats.update(groups=1,wins=wins,mixed=int(0<wins<4),zero=int(wins==0),
                             commands=sum(len(r["commands"]) for r in group),rides=len(group))
        if (i+1)%10==0:
            print("paired training starts",i+1,flush=True)
    report=dict(totals=totals,registration=digest(OUT/"calibration-registration-v2.json"),
                gate=totals["prefix"]["mixed"]>totals["start"]["mixed"])
    course.register(OUT/"calibration-result.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
