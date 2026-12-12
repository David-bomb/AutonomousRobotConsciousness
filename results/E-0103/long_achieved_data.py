"""Подобрать две достигнутые цели разной дальности на префиксах одной настоящей поездки."""
from collections import Counter
from pathlib import Path
import random

from frontier_data import FOLDER, register_row, shape
from leader_frontier import OUT as SOURCE
from maze.grid import wave
from protocol import HERE, course, digest, read

OUT=HERE/"long-achieved"


def replay_goal(row,cell,distance,source,t,band):
    grid=[list(s) for s in row["grid"]]
    gx,gy=course.locate(row["grid"],"B")
    x,y=cell
    assert grid[y][x]=="." and grid[gy][gx]=="B"
    grid[gy][gx]="."
    grid[y][x]="B"
    task=register_row(dict(row,name=f"{row['name']}-reached-{band}",parent=row["name"],
                           grid=["".join(s) for s in grid],shortest=distance))
    assert task is not None and shape(task["grid"])==row["geometry"]
    env=course.CourseRide(task)
    for i,cmd in enumerate(source["commands"][:t],1):
        assert env.step(int(cmd))[1]==(i==t)
    r=env.record()
    assert r["success"] and r["shortest"]==task["feasible_length"] and distance<=r["shortest"]<=t
    return dict(task=task,record=r,position=cell,geometric=distance)


def paired(row,records):
    tid=row["task_id"]
    grid=tuple(row["grid"])
    levels={p:d for p,d,_ in wave(grid,[course.locate(grid,"A")])}
    rng=random.Random("E103-long-hindsight/"+tid)
    for idx in rng.sample(range(len(records)),len(records)):
        record=records[idx]
        env=course.CourseRide(row)
        first={}
        for i,cmd in enumerate(record["commands"],1):
            assert env.step(int(cmd))[1]==(i==record["steps"])
            x,y=env.view().position
            if grid[y][x]=="." and 17<=levels[x,y]<=96:
                first.setdefault((x,y),i)
        assert env.record()==record
        near=[p for p in first if levels[p]<=32]
        far=[p for p in first if levels[p]>=33]
        if not (near and far): continue
        rng.shuffle(far)
        for distant in far:
            earlier=[p for p in near if first[p]<first[distant]]
            if not earlier: continue
            close=rng.choice(earlier)
            return dict(index=idx,source_status=record["status"],original_goal_length=record["shortest"],
                        near=replay_goal(row,close,levels[close],record,first[close],"near"),
                        far=replay_goal(row,distant,levels[distant],record,first[distant],"far"))
    return None


def main():
    source=read(SOURCE/"calibration-result.json")
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    course.register(OUT/"inventory-registration.json",dict(code=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),
        rides=digest(SOURCE/"calibration-result.json"),previous=digest(HERE/"achieved-elite/complete.json"),
        design="From the frozen 1+8 native train rides of online28, find a near goal at geometric distance 17..32 followed by a farther reached goal at distance 33..96 on the same recorded ride. Choose a single ride per parent in a seeded random permutation; choose actual ordinary floor cells uniformly from eligible positions. Starting stocks, start position, walls and services stay fixed; separately replay each prefix on the altered goal and verify native success. Compare lengths, family coverage, service use and initial-stock requirements. No hidden variables or witness commands in the deployed learner.",
        rule="With at least 100 matched parents spanning at least six families, compare near versus far achieved targets on exactly the same parents and starting donor. Balance family and parent draws. Record physical coverage and paired validation separately from true online GRPO."))
    counts=Counter()
    families=Counter()
    cases={}
    for tid,row in sorted(tasks.items()):
        if (HERE/"verified-target.json").exists(): return
        assert row["geometry"] not in excluded and "train" in row["name"]
        src=SOURCE/"calibration"/(tid+".json")
        assert digest(src)==source["labels"][tid]["tape"]
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            d=read(src)
            course.register(path,dict(task=tid,source=digest(src),pair=paired(row,[d["greedy"],*d["sampled"]])))
        doc=read(path)
        assert doc["source"]==source["labels"][tid]["tape"]
        pair=doc["pair"]
        if pair is None: continue
        a,b=pair["near"],pair["far"]
        assert b["record"]["commands"].startswith(a["record"]["commands"]) and a["record"]["steps"]<b["record"]["steps"]
        cases[tid]=digest(path)
        families[row["family"]]+=1
        counts.update(parents=1,failed_source=int(pair["source_status"]!="SUCCESS"),
                      near_length=a["record"]["shortest"],far_length=b["record"]["shortest"],
                      near_commands=a["record"]["steps"],far_commands=b["record"]["steps"],
                      near_service=int(a["record"]["refuels"]+a["record"]["repairs"]>0),
                      far_service=int(b["record"]["refuels"]+b["record"]["repairs"]>0))
    gate=len(cases)>=100 and len(families)>=6
    course.register(OUT/"inventory.json",dict(registration=digest(OUT/"inventory-registration.json"),counts=counts,
                                       families=families,eligible=gate,cases=cases))
    print("Achieved near/far native training prefixes",dict(counts),dict(families),gate,flush=True)


if __name__=="__main__":
    main()
