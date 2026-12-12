"""Независимая сверка категорий риска полным физическим проездом всех кратчайших путей на учебных примерах."""
from collections import defaultdict
from pathlib import Path

from geodesic_risk import FOLDER, HERE, course, digest, read, destination, wave, Move
from maze.environment import Environment


def enumerate_routes(row,limit):
    grid=tuple(row["grid"])
    start,goal=(course.locate(grid,ch) for ch in "AB")
    distance={p:d for p,d,_ in wave(grid,[goal])}
    edges={}
    counts={goal:1}
    for p,d in sorted(distance.items(),key=lambda z:z[1]):
        if not d or d>distance[start]:
            continue
        choices=[(m,q) for m in Move if (q:=destination(grid,p,m)) is not None and distance[q]==d-1]
        edges[p]=choices
        counts[p]=min(limit+1,sum(counts[q] for _,q in choices))
    if counts[start]>limit:
        return None
    routes=[]
    def visit(p,actions):
        if p==goal:
            routes.append(actions)
            return
        for move,n in edges[p]:
            visit(n,actions+(move,))
    visit(start,())
    assert len(routes)==counts[start]
    return routes


def works(level,actions):
    e=Environment(level)
    for action in actions:
        e.step(action)
        if e.status.name!="RUNNING":
            return e.status.name=="SUCCESS"
    return False


def main():
    audit=read(HERE/"coverage/geodesic-risks.json")
    rows={r["task_id"]:r for pool in read(FOLDER/"train.json").values() for r in pool}
    selected=defaultdict(list)
    for tid,expected in audit["train_task_types"].items():
        if len(selected[expected])>=5:
            continue
        row=rows[tid]
        routes=enumerate_routes(row,256)
        if not routes:
            continue
        native=course.CourseRide(row).env.level
        off=course.CourseRide(dict(row,grid=[line.replace("F",".").replace("R",".") for line in row["grid"]])).env.level
        wins=sum(works(native,actions) for actions in routes)
        optional=works(off,routes[0])
        if wins==0:
            actual="no_safe_geodesic"
        elif wins<len(routes):
            actual="some_geodesics_unsafe"
        else:
            actual="all_safe_no_service_needed" if optional else "all_safe_service_required"
        assert expected==actual
        selected[expected].append(dict(task=tid,paths=len(routes),physical_finishes=wins,disabled_finish=optional))
    assert len(selected)==4 and all(len(g)==5 for g in selected.values())
    result=dict(source=digest(HERE/"coverage/geodesic-risks.json"),script=digest(Path(__file__)),cases=selected,
                paths=sum(c["paths"] for g in selected.values() for c in g),disabled_checks=20)
    course.register(HERE/"coverage/geodesic-physical-check.json",result)
    print("verified",len(selected),"strata",result["paths"],"native trips, disabled checks",result["disabled_checks"],flush=True)


if __name__=="__main__":
    main()
