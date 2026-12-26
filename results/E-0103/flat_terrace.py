"""Воспроизвести 18-ю группу на одном учебном старте без передачи запасов модели."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from protocol import HERE,course,digest,read
from service_first_loss import Reachability,snapshot
from achieved_inventory import OUT as BANK
from flat_adam_pairs import OUT as PAIRS

OUT=HERE/"flat-terrace"
TASK="e18-train-terraces-014-achieved-8"


def replay(task,tape,solver):
    ride=course.CourseRide(task)
    s=snapshot(ride.env)
    seen={s[0]}
    visits=[]
    for i,c in enumerate(tape["commands"],1):
        next_s=solver.step(s,int(c))
        assert ride.step(int(c))[1]==(i==tape["steps"])
        assert snapshot(ride.env)==next_s
        x,y=next_s[0]
        if next_s[0]!=s[0] and task["grid"][y][x]in "FR":
            visits.append(task["grid"][y][x])
        seen.add(next_s[0])
        s=next_s
    assert ride.record()==tape
    assert (visits.count("F"),visits.count("R"))==(tape["refuels"],tape["repairs"])
    return dict(steps=tape["steps"],cells=len(seen),revisited=tape["steps"]+1-len(seen)-tape["bumps"],
                bumps=tape["bumps"],outcome=tape["status"],visits=dict(Counter(visits)),reward=tape["actual_return"])


def main():
    source=read(PAIRS/"result.json")
    task,=[t for t in read(BANK/"train.json")["d8"]if t["name"]==TASK]
    env=course.CourseRide(task)
    sim=env.env
    solver=Reachability(sim.level.grid,sim.level.goal,sim.limit,sim.health_period)
    assert env.shortest==task["shortest"]==8 and sim.limit==9200
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),task=task["task_id"],
                  inputs=digest(BANK/"train.json"),check=digest(HERE/"service_first_loss.py"),
                  comparisons=digest(PAIRS/"result.json"),design="All 8 x 32 observed rides on the shared "
                  "18th sampled training start, full native physics including all service effects."))
    results={}
    for key,v in source["points"].items():
        if not key.endswith("g32"):continue
        for arm in ("default","skip"):
            p=v[arm]
            folder=HERE/p["folder"]
            with (folder.parent/"groups.jsonl").open("rb")as f:
                lines=[next(f)for i in range(p["groups"])]
            prev,g=[json.loads(line)for line in lines[16:18]]
            assert g["group"]==18 and g["task"]==task["task_id"] and len(g["rides"])==32
            assert digest(folder/"summary.json")==p["summary"]
            saved=[replay(task,z,solver) for z in g["rides"]]
            steps=sum(z["steps"]for z in saved)
            updates=g["updates"]-prev["updates"]
            assert steps==g["commands"]-prev["commands"]
            counts=Counter(z["outcome"]for z in saved)
            features=dict(steps=steps,commands=p["commands"],updates=updates,total_updates=p["updates"],
                statuses=counts,median=median(z["steps"]for z in saved),longest=max(z["steps"]for z in saved),
                refuels=sum(z["visits"].get("F",0)for z in saved),repairs=sum(z["visits"].get("R",0) for z in saved),
                reward=sum(z["reward"]for z in saved)/len(saved))
            results[key+"-"+arm]=dict(group=sha256(lines[17]).hexdigest(),values=features,cases=saved)
            print(key,arm,steps,p["commands"],updates,p["updates"],counts["LIMIT"],features["median"],flush=True)
    assert len(results)==8
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),results=results))


if __name__=="__main__":main()
