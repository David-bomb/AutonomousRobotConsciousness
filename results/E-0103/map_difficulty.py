"""Выполнимость без обслуживания и обязательный обход в двух наборах учебных задач."""
from collections import Counter
from pathlib import Path

from frontier_data import BANDS, FOLDER
from maze.grid import destination, wave
from maze.interface import Move
from protocol import HERE, SEED, course, digest, read
from retry_candidates import OUT as RETRY


def label(row):
    grid=tuple(row["grid"])
    start,goal=(course.locate(grid,ch) for ch in "AB")
    distance={p:d for p,d,_ in wave(grid,[goal])}
    shortest=distance[start]
    feasible=row["feasible_length"]
    assert feasible>=shortest
    # With disabled stations and successful arrival at zero stock, the stock constraint
    # is exactly d<=fuel and d<=health*health_period. Check it on each native level.
    plain=dict(row,grid=[line.replace("F",".").replace("R",".") for line in grid])
    off=course.CourseRide(plain)
    enough=shortest<=min(row["fuel"],row["health"]*off.env.health_period)
    assert off.shortest==(shortest if enough else None)
    if enough:
        assert shortest==feasible
    def goal_distance(p):
        return max(abs(goal[0]-p[0]),abs(goal[1]-p[1]))
    neighbors=[p for m in Move if (p:=destination(grid,start,m)) is not None]
    direct=[p for p in neighbors if distance[p]==shortest-1]
    assert direct
    return dict(geometric=shortest,feasible=feasible,service_required=not enough,
                service_adds_distance=feasible>shortest,legal_at_start=len(neighbors),
                initial_detour=all(goal_distance(p)>=goal_distance(start) for p in direct))


def analyze(rows,records):
    assert set(records)=={r["name"] for r in rows}
    counts=Counter()
    details={}
    for row in rows:
        meta=label(row)
        name=row["name"]
        rec=records[name]
        assert rec["shortest"]==meta["feasible"]
        win=rec["status"]=="SUCCESS"
        for cat in ("all","service_required" if meta["service_required"] else "no_service_needed",
                    "initial_detour" if meta["initial_detour"] else "goalward_shortest_start"):
            counts[cat]+=1
            counts[cat+"_wins"]+=win
        if meta["service_adds_distance"]:
            counts["service_adds_distance"]+=1
            counts["service_adds_distance_wins"]+=win
        details[name]=dict(**meta,donor_finish=win)
    return dict(counts=counts,cases=details)


def main():
    train=read(FOLDER/"train.json")
    probe=read(FOLDER/"probe.json")
    allowed=read(RETRY/"candidates.json")["labels"]
    baseline=HERE/"baselines"/f"grpo-{SEED}"
    tape={item["name"]:item["greedy"] for p in sorted((RETRY/"calibration").glob("batch-*.json")) for item in read(p)}
    assert len(allowed)==len(tape)==720
    result={}
    for b in BANDS:
        rows=[r for r in train[b] if r["task_id"] in allowed]
        assert len(rows)==120
        result[b]=dict(train=analyze(rows,{r["name"]:tape[r["name"]] for r in rows}),
                       heldout=analyze(probe[b],{r["name"]:r for r in read(baseline/"frontier-probe"/b/"rides.json")}))
        print(b,[(side,dict(data["counts"])) for side,data in result[b].items()],flush=True)
    course.register(FOLDER/"map-difficulty.json",dict(train=digest(FOLDER/"train.json"),heldout=digest(FOLDER/"probe.json"),
           labels=digest(RETRY/"candidates.json"),weights=read(baseline/"summary.json")["weights"],
           script=digest(Path(__file__)),bands=result))


if __name__=="__main__":
    main()
