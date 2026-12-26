"""Учебные префиксы и суффиксы одной дороги для сравнения двух способов упростить карту."""
from collections import Counter
from pathlib import Path
import random

from frontier_data import BANDS, FOLDER, register_row, shape
from linked_inventory import agenda
from parent_tasks import OUT as PARENTS
from protocol import HERE, course, digest, read

OUT=HERE/"endpoint-course"
SIDES=("prefix","suffix")


def relocate(row,marker,position,length,side):
    grid=[list(line) for line in row["grid"]]
    original=course.locate(row["grid"],marker)
    assert grid[position[1]][position[0]]=="."
    grid[original[1]][original[0]]="."
    grid[position[1]][position[0]]=marker
    data=dict(row,name=f"{row['name']}-{side}-{length}",grid=["".join(line) for line in grid],
              parent=row["name"],shortest=length)
    result=register_row(data)
    if result is None or result["feasible_length"]!=length:
        return None
    assert shape(result["grid"])==row["geometry"]
    return result


def physical(row,commands):
    ride=course.CourseRide(row)
    for action in commands:
        _,done=ride.step(int(action))
        if done:
            break
    return ride.env.steps==len(commands) and ride.record()["success"]


def matched(row):
    start=course.locate(row["grid"],"A")
    route=agenda(row,[start])
    assert route is not None
    ride=course.CourseRide(row)
    positions=[start]
    for action in route:
        ride.step(int(action))
        positions.append(ride.env.position)
    pairs=[]
    rng=random.Random("E103-endpoint/"+row["geometry"])
    for i,limit in enumerate((2,4,8,16,32)):
        low=1 if i==0 else limit//2+1
        candidates=list(range(low,min(limit,len(route)-1)+1))
        rng.shuffle(candidates)
        for n in candidates:
            forward=positions[n]
            backward=positions[len(route)-n]
            if any(row["grid"][y][x]!="." for x,y in (forward,backward)):
                continue
            prefix=relocate(row,"B",forward,n,"prefix")
            suffix=relocate(row,"A",backward,n,"suffix")
            if prefix and suffix and physical(prefix,route[:n]) and physical(suffix,route[-n:]):
                pairs.append((prefix,suffix))
                break
        else:
            return None
    return pairs,route


def main():
    source=FOLDER/"train.json"
    originals={r["task_id"]:r for r in read(source)["native"]}
    selected=read(PARENTS/"tasks.json")["selected"]
    forbidden={r["geometry"] for pool in read(FOLDER/"probe.json").values() for r in pool}
    forbidden.update(shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev"))
    candidates={f:[] for f in selected}
    for f,group in selected.items():
        for case in group:
            row=originals[case["tasks"][-1]]
            assert row["geometry"] not in forbidden and "train" in row["name"]
            ok=matched(row)
            if ok:
                pairs,route=ok
                candidates[f].append((row,pairs,route))
    available={f:len(group) for f,group in candidates.items()}
    width=min(available.values())
    assert width>=2
    bank={side:[] for side in SIDES}
    schedule={}
    witness={}
    first_moves=Counter()
    for f,group in candidates.items():
        schedule[f]=[]
        for row,pairs,route in random.Random("E103-endpoint-balance/"+f).sample(group,width):
            ids={side:[] for side in SIDES}
            for pair in pairs:
                for side,r in zip(SIDES,pair,strict=True):
                    bank[side].append(r)
                    ids[side].append(r["task_id"])
            schedule[f].append(dict(parent=row["geometry"],native=row["task_id"],**ids))
            witness[row["task_id"]]=dict(route=route,lengths=[p["feasible_length"] for p,s in pairs])
            first_moves[route[0]]+=1
    ids=[r["task_id"] for pool in bank.values() for r in pool]
    assert len(set(ids))==len(ids)==width*10*10
    course.register(OUT/"train.json",bank)
    course.register(OUT/"witness.json",witness)
    course.register(OUT/"tasks.json",dict(train=digest(OUT/"train.json"),available=available,width=width,
                    bands=BANDS,parents=schedule,original_source=digest(source),first_moves=first_moves,
                    parents_source=digest(PARENTS/"tasks.json"),witness=digest(OUT/"witness.json"),script=digest(Path(__file__))))
    print("Paired geometries",width*10,"available",available,"new train rows",len(ids),flush=True)


if __name__=="__main__":
    main()
