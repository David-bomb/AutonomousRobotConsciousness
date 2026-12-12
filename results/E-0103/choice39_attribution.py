"""Проверить, удерживает ли ученик успешное продолжение после собственной полезной команды."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch

from early_family39 import LEADER
from frontier_data import FOLDER
from full_native_release_data import signature
from leader39_choice_student import ARMS, OUT as MODELS
from leader39_own_choices import OUT as OBS
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from teacher_fork_probe import choose_many, drive
from train_policy_drift import network

OUT=HERE/"choice39-attribution"


def main():
    torch.set_num_threads(1)
    tasks=read(FOLDER/"train.json")["native"]
    parents={x["task"]:x for x in read(MODELS/"data.json")["parents"]}
    assert len(parents)==301 and len(tasks)==960
    arms=[(a,2048) for a in ARMS]+[(a,16) for a in ("prior-native","margin-native")]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),registration=digest(MODELS/"registration.json"),
                    data=digest(MODELS/"data.json"),source=digest(LEADER/"weights.pt"),points=arms,
                    design="For each prespecified frozen student count full free native train960 finishes across "
                           "138 helpful, 163 protective and 659 other native starts. Restore all 301 identical "
                           "source39 prefixes, measure its chosen command and completion when driving freely from "
                           "the prefix. Separately force the single authenticated winning command and give the rest "
                           "of the trajectory to that SAME student. This separates action choice from ability to "
                           "retain the winning suffix under transferred weights. Check actual presence of the exact "
                           "encoded context in its free ride. Report both gains and losses. No interventions on dev."))
    reports={}
    for arm,step in arms:
        root=MODELS/arm/"models/warm"/str(step)
        if not (root/"summary.json").exists(): continue
        net=network(root/"weights.pt")
        key=f"{arm}-{step}"
        dest=OUT/key
        course.register(dest/"weights.json",dict(weights=digest(root/"weights.pt"),summary=digest(root/"summary.json")))
        groups=defaultdict(Counter)
        hashes={}
        for i in range(0,len(tasks),20):
            if (HERE/"verified-target.json").exists(): return
            batch=tasks[i:i+20]
            free_file=dest/"free"/f"{i:04d}.json"
            if not free_file.exists(): course.register(free_file,rides(net,batch,0.,SEED))
            hashes[free_file.relative_to(dest).as_posix()]=digest(free_file)
            for row,free in zip(batch,read(free_file),strict=True):
                tid=row["task_id"]
                src=OBS/"cases"/(tid+".json")
                original=read(src)["base"]
                assert free["name"]==original["name"]==row["name"]
                def free_counts(c):
                    c.update(n=1,source=original["success"],free=free["success"],
                             gained=free["success"] and not original["success"],lost=original["success"] and not free["success"])
                free_counts(groups["all"])
                if tid not in parents:
                    free_counts(groups["other"])
                    continue
                p=parents[tid]
                assert digest(src)==p["source"] and p["helpful"]!=original["success"]
                c=groups["helpful" if p["helpful"] else "protective"]
                free_counts(c)
                case=dest/"cases"/(tid+".json")
                if not case.exists():
                    env=course.CourseRide(row)
                    for a in original["commands"][:p["step"]]: assert not env.step(int(a))[1]
                    view=env.view()
                    cache={}
                    choose_many(net,[view],cache)
                    cmd=cache[view]
                    held=deepcopy(env)
                    _,actual=drive(net,env,cache)
                    if cmd==p["winner"]:
                        forced=actual
                    elif held.step(p["winner"])[1]:
                        forced=held.record()
                    else:
                        _,forced=drive(net,held,cache)
                    assert actual["commands"][p["step"]]==str(cmd) and forced["commands"][p["step"]]==str(p["winner"])
                    free_env=course.CourseRide(row)
                    target=signature(view)
                    seen=False
                    for a in free["commands"]:
                        if signature(free_env.view())==target: seen=True
                        free_env.step(int(a))
                    assert free_env.record()==free
                    course.register(case,dict(cmd=cmd,seen=seen,restored=actual,winning_command_then_student=forced))
                d=read(case)
                hashes[case.relative_to(dest).as_posix()]=digest(case)
                c.update(chose_winner=d["cmd"]==p["winner"],reached_context=d["seen"],restored=d["restored"]["success"],
                         forced_win=d["winning_command_then_student"]["success"],
                         forced_gains=not d["restored"]["success"] and d["winning_command_then_student"]["success"],
                         forced_losses=d["restored"]["success"] and not d["winning_command_then_student"]["success"])
        assert [groups[k]["n"] for k in ("helpful","protective","other")]==[138,163,659]
        reports[key]=dict(groups=groups,files=hashes,weights=digest(root/"weights.pt"),dev=read(root/"summary.json")["dev"])
        course.register(dest/"report.json",reports[key])
        print("Attribution of reached decisions",key,{k:(v["free"],v["restored"],v["forced_win"]) for k,v in groups.items()},flush=True)
    if len(reports)==len(arms):
        course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
                        points={k:digest(OUT/k/"report.json") for k in reports},scores={k:v["groups"] for k,v in reports.items()}))


if __name__=="__main__": main()
