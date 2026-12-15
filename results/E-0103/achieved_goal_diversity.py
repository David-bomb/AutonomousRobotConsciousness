"""Сколько разных достигнутых финишей можно показать на том же старте и той же дистанции."""
from collections import Counter, defaultdict
from pathlib import Path
import random

from achieved34_train import OUT as TRIPS
from achieved_inventory import OUT as SOURCE
from endpoint_data import relocate
from frontier_data import FOLDER
from maze.grid import wave
from protocol import HERE, course, digest, read

OUT=HERE/"achieved-goal-diversity"


def first_move(row,commands):
    env=course.CourseRide(row)
    start=env.env.position
    for a in commands:
        env.step(int(a))
        if env.env.position!=start: return int(a)
    raise ValueError("A successful source prefix never moved")


def match(row,old,provenance,trips):
    start=course.locate(row["grid"],"A")
    orig_goal=course.locate(row["grid"],"B")
    dist={p:d for p,d,_ in wave(tuple(row["grid"]),[start])}
    old_cells={course.locate(b["grid"],"B") for b in old}
    radii={b["feasible_length"] for b in old}
    backward={p:d for p,d,_ in wave(tuple(row["grid"]),[orig_goal])}
    options=defaultdict(list)
    for j,tr in enumerate(trips):
        env=course.CourseRide(row)
        first={}
        move=None
        for i,a in enumerate(tr["commands"],1):
            assert env.step(int(a))[1]==(i==tr["steps"])
            pos=env.env.position
            if move is None and pos!=start: move=int(a)
            x,y=pos
            if pos not in old_cells and row["grid"][y][x]=="." and dist[pos] in radii:
                first.setdefault(pos,dict(ride=j,step=i,first=move))
        assert env.record()==tr
        for p,c in first.items(): options[p].append(c)
    result={}
    rng=random.Random("E103-equal-radius-achieved/"+row["task_id"])
    for b in sorted(old,key=lambda q:q["task_id"]):
        tid=b["task_id"]
        old_pos=course.locate(b["grid"],"B")
        d=b["feasible_length"]
        source=provenance[tid]
        assert source["geometric"]==dist[old_pos]==d
        old_heading=first_move(row,source["audit_commands"])
        preferred={old_heading}
        cells=sorted(p for p in options if dist[p]==d)
        rng.shuffle(cells)
        more=[]
        while cells and len(more)<3:
            i=next((i for i,p in enumerate(cells) if any(c["first"] not in preferred for c in options[p])),0)
            pos=cells.pop(i)
            alt=[c for c in options[pos] if c["first"] not in preferred]
            c=min(alt or options[pos],key=lambda c:(c["step"],c["ride"]))
            task=relocate(row,"B",pos,d,f"more-reached-{pos[0]}-{pos[1]}")
            if task is None: continue
            env=course.CourseRide(task)
            tape=trips[c["ride"]]["commands"][:c["step"]]
            for h,a in enumerate(tape,1): assert env.step(int(a))[1]==(h==len(tape))
            r=env.record()
            assert r["success"] and r["shortest"]==d and r["commands"]==tape and task["geometry"]==row["geometry"]
            assert task["fuel"]==b["fuel"] and task["health"]==b["health"] and course.locate(task["grid"],"A")==start
            more.append(dict(**c,task=task,record=r,off_geodesic=d+backward[pos]>dist[orig_goal]))
            preferred.add(c["first"])
        result[tid]=dict(original_heading=old_heading,length=d,extra=more)
    return result


def main():
    spec=dict(driver=digest(Path(__file__)),baseline=digest(SOURCE/"train.json"),provenance=digest(SOURCE/"sources.json"),
              trace=digest(TRIPS/"result.json"),train=digest(FOLDER/"train.json"),bank_that_led_to_34=digest(HERE/"achieved-elite/complete.json"),
              design="For each of the 1865 earlier hindsight goals use the same parent A, walls/stations/stocks and exact geometric and native feasible length. Search for up to three other actual floor cells reached by the fixed online34 greedy+eight sampled native train trips. Exclude all existing reached goals of the parent. Prefer a distinct observed first physical movement, then a short witnessed prefix. Each new A-to-new-B action tape must actually finish with the unmodified simulator. Preserve every original stratum, including all with no eligible alternative. Compare goal diversity at fixed parent/length draws if >=150 strata on >=100 parents in six families have extra goals and >=50 strata admit a different first physical move. No online collector or evaluation may read witness commands.")
    course.register(OUT/"inventory-registration.json",spec)
    labels=read(TRIPS/"result.json")["labels"]
    src=read(SOURCE/"sources.json")
    parents={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    by=defaultdict(list)
    for rows in read(SOURCE/"train.json").values():
        for r in rows: by[src[r["task_id"]]["task"]].append(r)
    counts=Counter()
    families=defaultdict(Counter)
    matched=set()
    files={}
    for tid,old in sorted(by.items()):
        if (HERE/"verified-target.json").exists(): return
        row=parents[tid]
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            f=TRIPS/"cases"/(tid+".json")
            assert digest(f)==labels[tid]["tape"]
            tr=read(f)
            course.register(path,dict(task=tid,source=digest(f),matches=match(row,old,src,[tr["greedy"],*tr["sampled"]])))
        doc=read(path)
        assert doc["source"]==labels[tid]["tape"]
        files[tid]=digest(path)
        for m in doc["matches"].values():
            extras=m["extra"]
            if extras: matched.add(tid)
            for bucket in (counts,families[row["family"]]):
                bucket.update(strata=1,matched=bool(extras),extras=len(extras),
                              new_heading=any(e["first"]!=m["original_heading"] for e in extras),
                              three=len(extras)==3,commands=sum(e["record"]["steps"] for e in extras))
    assert counts["strata"]==len(src)==1865
    gate=counts["matched"]>=150 and len(matched)>=100 and sum(v["matched"]>0 for v in families.values())>=6 and counts["new_heading"]>=50
    course.register(OUT/"inventory.json",dict(registration=digest(OUT/"inventory-registration.json"),parents=len(by),
                    matched_parents=len(matched),counts=counts,families=families,eligible=gate,cases=files))
    print("Fixed-distance goals",dict(counts),len(matched),gate,flush=True)


if __name__=="__main__": main()
