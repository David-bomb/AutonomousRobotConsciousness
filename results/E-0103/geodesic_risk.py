"""Проверка всех геометрически кратчайших маршрутов на соблюдение штатных запасов."""
from collections import Counter
from pathlib import Path

from frontier_data import FOLDER
from protocol import DEV, HERE, course, digest, read
from maze.grid import destination, wave
from maze.interface import Move
from retry_candidates import OUT as BANK


def shortest_routes(row):
    grid=tuple(row["grid"])
    start,goal=(course.locate(grid,ch) for ch in "AB")
    distances={p:d for p,d,_ in wave(grid,[goal])}
    d=distances[start]
    env=course.CourseRide(course.enriched(row))
    if env.shortest is None:
        return "unreachable"
    if env.shortest>d:
        return "no_safe_geodesic"
    assert env.shortest==d
    if d<=min(row["fuel"],row["health"]*env.env.health_period):
        return "all_safe_no_service_needed"
    # Every geodesic advances to a neighbour one wave layer nearer the goal.
    # Per-cell component minima need not come from the same route. A single
    # exhausted component suffices to witness an unsafe route. Otherwise both
    # lower bounds hold on every prefix reaching that cell.
    states={start:(row["fuel"],row["health"])}
    for step in range(1,d+1):
        next_states={}
        for p,(fuel,health) in states.items():
            for move in Move:
                n=destination(grid,p,move)
                if n is None or distances[n]!=d-step:
                    continue
                tile=grid[n[1]][n[0]]
                sf=100 if tile=="F" else fuel-1
                sh=100 if tile=="R" else health-int(step%env.env.health_period==0)
                if n!=goal and min(sf,sh)<=0:
                    return "some_geodesics_unsafe"
                of,oh=next_states.get(n,(sf,sh))
                next_states[n]=(min(sf,of),min(sh,oh))
        states=next_states
    assert set(states)=={goal}
    return "all_safe_service_required"


def main():
    course_data=read(FOLDER/"train.json")
    bank={r["task_id"]:r for pool in course_data.values() for r in pool}
    donor={item["name"]:item["greedy"] for p in (BANK/"calibration").glob("batch-*.json") for item in read(p)}
    selected=read(BANK/"registration.json")["tasks"]
    results={}
    samples={}
    for band,tid in selected:
        row=bank[tid]
        assert "train" in row["name"]
        kind=shortest_routes(row)
        counts=results.setdefault(band,{}).setdefault(kind,Counter())
        counts.update(n=1,won=int(donor[row["name"]]["status"]=="SUCCESS"))
        samples[tid]=kind
    baseline=read(HERE/"baselines/grpo-95002/dev/rides.json")
    wins={r["name"] for r in baseline if r["status"]=="SUCCESS"}
    held={}
    for row in course.assess_rows("dev"):
        counts=held.setdefault(shortest_routes(row),Counter())
        counts.update(n=1,won=int(row["name"] in wins))
    assert sum(c["n"] for c in held.values())==100 and sum(c["won"] for c in held.values())==23
    course.register(HERE/"coverage/geodesic-risks.json",dict(script=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
                    labels=digest(BANK/"registration.json"),train_bands=results,train_task_types=samples,dev_bank=digest(DEV),dev_totals=held))
    print("dev",held,"train native",results["native"],flush=True)


if __name__=="__main__":
    main()
