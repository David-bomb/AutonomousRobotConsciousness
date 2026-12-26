"""Выяснить, какие учебные цели реально достигались в неудачных поездках по 960 исходным картам."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from endpoint_data import physical, relocate
from frontier_data import FOLDER
from maze.grid import wave
from protocol import HERE, course, digest, read

OUT=HERE/"achieved-goals"
BINS=((5,8),(9,16),(17,32))
SOURCE="grpo-g4-grpo-s95002-family-fixed-r2"


def main():
    source=HERE/"runs"/SOURCE
    latest=max(source.glob("*/summary.json"),key=lambda p:int(p.parent.name))
    point=read(latest)
    tape=source/"groups.jsonl"
    train=FOLDER/"train.json"
    rows={r["task_id"]:r for r in read(train)["native"]}
    course.register(OUT/"inventory-registration.json",dict(train=digest(train),tape=digest(tape),freeze=digest(latest),
            native=len(rows),script=digest(Path(__file__)),bands=BINS,source=SOURCE,
            selection="First acquired quartet at each original training start. For each radius select one ordinary floor cell reached in a failed episode, uniformly among distinct cells. Preserve source, services and stocks. Count all 960 parents before considering training."))
    seen=set()
    totals=Counter()
    available=defaultdict(Counter)
    bank=defaultdict(list)
    provenance={}
    with tape.open(encoding="utf-8") as file:
        for line in file:
            g=json.loads(line)
            if g["task"] not in rows or g["task"] in seen:
                continue
            tid=g["task"]
            seen.add(tid)
            row=rows[tid]
            grid=tuple(row["grid"])
            start=course.locate(grid,"A")
            goal=course.locate(grid,"B")
            forward={p:d for p,d,_ in wave(grid,[start])}
            backward={p:d for p,d,_ in wave(grid,[goal])}
            visited={}
            for j,record in enumerate(g["rides"]):
                totals["rides"]+=1
                totals["commands"]+=record["steps"]
                if record["success"]:
                    totals["wins"]+=1
                    continue
                ride=course.CourseRide(row)
                for step,a in enumerate(record["commands"],1):
                    ride.step(int(a))
                    x,y=ride.env.position
                    if grid[y][x]=="." and (x,y) not in visited:
                        visited[x,y]=(j,step)
                assert ride.record()==record
            for lo,hi in BINS:
                band=f"d{hi}"
                possible=[p for p in visited if lo<=forward[p]<=hi]
                if not possible:
                    continue
                rng=random.Random(f"E103-achieved/{tid}/{hi}")
                rng.shuffle(possible)
                for p in possible:
                    j,step=visited[p]
                    moves=g["rides"][j]["commands"][:step]
                    # Check native feasibility independently. Stock constraints may
                    # require a longer detour than geometric distance.
                    new=relocate(row,"B",p,forward[p],"achieved")
                    if new is not None and physical(new,moves):
                        break
                else:
                    continue
                bank[band].append(new)
                info=available[row["family"]]
                info[band]+=1
                indirect=forward[p]+backward[p]>forward[goal]
                info[band+"_off_geodesic"]+=int(indirect)
                provenance[new["task_id"]]=dict(task=tid,group=g["group"],ride=j,first_hit=step,
                      geometric=forward[p],off_geodesic=indirect,terminal=g["rides"][j]["status"],audit_commands=moves)
    assert len(seen)==len(rows)==960 and totals["rides"]==3840 and g["group"]==point["groups"]
    assert len(provenance)==sum(map(len,bank.values()))
    course.register(OUT/"train.json",bank)
    course.register(OUT/"sources.json",provenance)
    result=dict(registration=digest(OUT/"inventory-registration.json"),totals=totals,counts=available,
                by_band={k:len(v) for k,v in bank.items()},train=digest(OUT/"train.json"),sources=digest(OUT/"sources.json"))
    course.register(OUT/"inventory.json",result)
    print("Source",totals,"eligible",result["by_band"],"off original geodesic",
          {b:sum(v[b+"_off_geodesic"] for v in available.values()) for b in bank},flush=True)


if __name__=="__main__":
    main()
