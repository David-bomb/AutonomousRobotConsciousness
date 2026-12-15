"""Учебные геометрии, где старт следующей дистанции продолжает дорогу к той же цели."""
from collections import Counter, defaultdict
from pathlib import Path

from frontier_data import FOLDER
from maze.grid import destination, wave
from maze.interface import Move
from protocol import HERE, course, digest, read

OUT=HERE/"linked-course"
ORDER=("d8","d16","d32","native")


def agenda(row, starts):
    grid=tuple(row["grid"])
    stop=course.locate(grid,"B")
    targets=[*reversed(starts),stop]
    distances=[{p:d for p,d,_ in wave(grid,[goal])} for goal in targets[1:]]
    lengths=[dist[p] for dist,p in zip(distances,targets)]
    if not all(lengths) or sum(lengths)!=row["feasible_length"]:
        return None
    # Search only for a physically valid witness when preparing train maps.
    # No command or search result enters the actor, its reward, or its loss.
    env=course.CourseRide(row).env
    period=env.health_period
    states={(targets[0],row["fuel"],row["health"]):""}
    step=0
    for goal,table,length in zip(targets[1:],distances,lengths):
        for _ in range(length):
            step+=1
            new=defaultdict(list)
            for (p,f,h),route in states.items():
                for a,m in enumerate(Move):
                    n=destination(grid,p,m)
                    if n is None or table[n]!=table[p]-1:
                        continue
                    tile=grid[n[1]][n[0]]
                    nf=100 if tile=="F" else f-1
                    nh=100 if tile=="R" else h-int(step%period==0)
                    if n!=stop and min(nf,nh)<=0:
                        continue
                    bucket=new[n]
                    if any(f0>=nf and h0>=nh for f0,h0,tr in bucket):
                        continue
                    new[n]=[(f0,h0,tr) for f0,h0,tr in bucket if not (nf>=f0 and nh>=h0)]
                    new[n].append((nf,nh,route+str(a)))
            states={(p,f,h):tr for p,values in new.items() for f,h,tr in values}
            if not states:
                return None
        assert all(p==goal for p,f,h in states)
    route=next(iter(states.values()))
    physical=course.CourseRide(row)
    for a in map(int,route):
        physical.step(a)
    assert physical.record()["status"]=="SUCCESS" and physical.env.steps==row["feasible_length"]
    return route


def main():
    train=read(FOLDER/"train.json")
    groups=defaultdict(dict)
    for band in ORDER:
        for r in train[band]:
            groups[r["geometry"]][band]=r
    found=defaultdict(list)
    checked=Counter()
    for rows in groups.values():
        if not all(b in rows for b in ORDER):
            continue
        row=rows["native"]
        checked[row["family"]]+=1
        starts=[course.locate(rows[b]["grid"],"A") for b in ORDER]
        assert all(r["fuel"]==row["fuel"] and r["health"]==row["health"] for r in rows.values())
        route=agenda(row,starts)
        if route is None:
            continue
        lengths=[rows[b]["feasible_length"] for b in ORDER]
        if lengths!=sorted(set(lengths)):
            continue
        physical=course.CourseRide(row)
        enter={}
        for i,a in enumerate(route):
            if physical.env.position in starts:
                enter[physical.env.position]=i
            physical.step(int(a))
        if not all(p in enter and len(route)-enter[p]==l for p,l in zip(starts,lengths)):
            continue
        found[row["family"]].append(dict(parent=row["geometry"],tasks=[rows[b]["task_id"] for b in ORDER],lengths=lengths,witness=route))
    counts={f:len(found[f]) for f in checked}
    course.register(OUT/"inventory.json",dict(train=digest(FOLDER/"train.json"),script=digest(Path(__file__)),
                    order=ORDER,checked=checked,eligible=counts,parents=dict(found)))
    print("full four-start chains by family",counts,"total",sum(counts.values()),flush=True)


if __name__=="__main__":
    main()
