"""Учебные старты разной глубины на реальных учебных геометриях лабиринтов."""
from collections import Counter, defaultdict
import random
import sys

from protocol import HERE, course, digest, identity, read
from detours import detour
from maze.grid import destination, wave
from maze.interface import Move

sys.path.insert(0,str(HERE.parent/"E-0018/audit"))
from audit_splits import shape


def prepare():
    rows=read(HERE/"train-pools.json")["6"]
    banned={shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    families=defaultdict(list)
    unique=set()
    for r in rows:
        geom=shape(r["grid"])
        if r.get("parent") or geom in unique:
            continue
        assert geom not in banned and "train" in r["name"]
        families[r["family"]].append(r)
        unique.add(geom)
    assert len(families)==10
    # The first twelve geometries per family are drawn before evaluating any of the new starts.
    sample=[]
    for family, members in sorted(families.items()):
        sample.extend(random.Random("E103/obstacles/"+family).sample(members,12))
    banks={}
    stats={}
    for radius in (4,8,16,24):
        name=f"detour{radius}"
        collected={}
        counts=Counter()
        for row in sample:
            variant=detour(row,radius,103042)
            if variant is None:
                counts["no_example"]+=1
                continue
            grid=tuple(variant["grid"])
            start,goal=(course.locate(grid,ch) for ch in "AB")
            dist={p:d for p,d,_ in wave(grid,[goal])}
            def direct(p):
                return max(abs(goal[0]-p[0]),abs(goal[1]-p[1]))
            moves=[n for m in Move if (n:=destination(grid,start,m)) is not None and dist.get(n)==dist[start]-1]
            assert moves and dist[start]>=direct(start)+2 and shape(grid)==shape(row["grid"])
            length=course.CourseRide(variant).shortest
            assert length==dist[start] and length<=radius
            strict=all(direct(n)>=direct(start) for n in moves)
            counts["initial_detour" if strict else "later_detour"]+=1
            key=identity(variant)
            # Replace inherited A/B-specific metadata for the relocated training start and goal.
            variant.update(task_id=key,feasible_length=length,group=row["group"],bridge=name,
                           initial_detour=strict,required="",parent=row["name"])
            collected[key]=variant
        assert collected
        banks[name]=list(collected.values())
        stats[name]=dict(counts=counts,n=len(collected),families=Counter(r["family"] for r in collected.values()))
    folder=HERE/"obstacle-bridge"
    course.register(folder/"train.json",banks)
    course.register(folder/"check.json",dict(stats=stats,sha256=digest(folder/"train.json"),source=digest(HERE/"train-pools.json"),
                                           script=digest(HERE/"obstacle_bridge.py"),parents=[r["name"] for r in sample]))
    print({k:v["counts"] for k,v in stats.items()},flush=True)


if __name__=="__main__":
    prepare()
