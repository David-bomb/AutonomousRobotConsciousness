"""Проверить эффект абсолютной позиции при одной и той же доступной геометрии."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import random

import torch
from early_family39 import LEADER
from frontier_data import FOLDER
from leader39_native_track import OUT as TRACK
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from train_policy_drift import network

OUT = HERE / "translated-native"


def frame(row):
    board = row["grid"]
    h,w = len(board),len(board[0])
    px,py = min(64-w,8),min(64-h,8)
    assert min(px,py)>=4
    result = []
    for x,y in ((1,1),(px-1,1),(1,py-1),(px-1,py-1)):
        wall = "#"*(w+px)
        grid = [wall]*y+["#"*x+line+"#"*(px-x) for line in board]+[wall]*(py-y)
        result.append((dict(row,name=f"{row['name']}-frame-{x}-{y}",grid=grid),x,y))
    return result


def native_transfer(row, shifted, x, y, record):
    src,actual = course.CourseRide(shifted),course.CourseRide(row)
    assert src.shortest == actual.shortest == row["feasible_length"]
    assert actual.env.limit <= src.env.limit and src.env.health_period == actual.env.health_period
    for i,cmd in enumerate(record["commands"],1):
        assert src.step(int(cmd))[1] == (i==record["steps"])
        ended = actual.step(int(cmd))[1]
        a,b = actual.env.position
        assert src.env.position==(a+x,b+y) and (src.env.fuel,src.env.health)==(actual.env.fuel,actual.env.health)
        if ended:
            break
    got = actual.record()
    assert got["status"]!="RUNNING"
    if got["steps"]==record["steps"]:
        assert src.record()==record
        if got["status"]!="LIMIT":
            assert all(got[k]==record[k] for k in ("success","actual_return","status","shortest","bumps","refuels","repairs"))
    else:
        assert got["status"]=="LIMIT" and got["steps"]==actual.env.limit
    return got


def divergence(row, left, right, traces):
    a,b = (r["commands"] for r in traces)
    if a==b:
        assert traces[0]["status"]==traces[1]["status"]
        return None
    t = next(i for i,(l,r) in enumerate(zip(a,b)) if l!=r)
    h,w = len(row["grid"]),len(row["grid"][0])
    views,memory=[],[]
    for shifted,x,y in (left,right):
        env = course.CourseRide(shifted)
        for cmd in a[:t]: assert not env.step(int(cmd))[1]
        v = env.view()
        views.append((v.position[0]-x,v.position[1]-y,v.dx,v.dy,v.window,v.fuel_distance,v.repair_distance,v.last_move,v.moved))
        memory.append(tuple(s[x:x+w] for s in v.memory[y:y+h]))
    assert views[0]==views[1] and memory[0]==memory[1]
    return dict(step=t,choices=[int(a[t]),int(b[t])],opposite_outcomes=traces[0]["success"]!=traces[1]["success"])


def main():
    torch.set_num_threads(1)
    banks = {s:read(FOLDER/(f+".json"))["native"] for s,f in (("train","train"),("held","probe"))}
    old = read(TRACK/"result.json")["budgets"]["4096"]
    base = {}
    for split,tasks in banks.items():
        for i in range(0,len(tasks),20):
            p=Path(split)/f"{i:04d}.json"
            f=TRACK/"4096"/p
            assert digest(f)==old["files"][p.as_posix()]
            for r,z in zip(tasks[i:i+20],read(f),strict=True):
                assert r["name"]==z["name"]
                base[r["task_id"]]=z
    groups=defaultdict(list)
    rows={r["task_id"]:r for tasks in banks.values() for r in tasks}
    for r in banks["train"]: groups[r["family"]].append(r["task_id"])
    split={"fit":[],"confirmation":[],"held":[r["task_id"] for r in banks["held"]]}
    for fam,ts in sorted(groups.items()):
        sel=random.Random("E103/translated-native/"+fam).sample(sorted(ts),24)
        split["fit"].extend(sel[:12])
        split["confirmation"].extend(sel[12:])
    assert len(set().union(*map(set,split.values())))==280
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)), source=digest(LEADER/"weights.pt"),
        track=digest(TRACK/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),split=split,
        design="Translate the ENTIRE original accessible labyrinth, A/B and all services together within four equal-sized "
               "auxiliary boards. Append min(8,64-size) solid cells per axis, with offsets one or padding-minus-one; "
               "at least one full solid layer on all sides. For a fixed native parent all four variants have equal "
               "physical time limit, shortest length, relative positions, supplies and reachable graph. Confirm on each "
               "pair's first divergent action that local window, service readings, relative goal, last move, moved flag "
               "and learned map restricted to the same original area coincide. The same Navigator39 receives each "
               "physical BlindView. Transfer every emitted tape to ORIGINAL A and count any earlier native step limit "
               "explicitly; require real original terminal success before recording a recovered geometry. Twelve fixed "
               "train parents per family followed by twelve disjoint confirmation parents per family and the separate "
               "40 held native parents. The latter is diagnostic only. Consider a train-only augmentation comparison "
               "if >=12/120 maps in EACH independent train panel change finish outcome between equal-size placements "
               "across >=3 families per panel. No alignment, multi-view selection, or padding on dev."))
    net=network(LEADER/"weights.pt")
    profiles={}
    files={}
    for panel,ids in split.items():
        counts=Counter()
        changed=Counter()
        for tid in ids:
            if (HERE/"verified-target.json").exists(): return
            row=rows[tid]
            f=OUT/panel/(tid+".json")
            if not f.exists():
                variants=frame(row)
                rr=rides(net,[q for q,_,_ in variants],0.,SEED)
                transfers=[native_transfer(row,q,x,y,z) for (q,x,y),z in zip(variants,rr,strict=True)]
                diag={f"{i}-{j}":divergence(row,variants[i],variants[j],(rr[i],rr[j])) for i,j in combinations(range(4),2)}
                course.register(f,dict(parent=tid,native=base[tid],framed=rr,transferred=transfers,comparisons=diag))
            z=read(f)
            files[tid]=digest(f)
            actual=z["transferred"]
            n=sum(r["success"] for r in actual)
            framewins=sum(r["success"] for r in z["framed"])
            if 0<framewins<4: changed[row["family"]]+=1
            counts.update(maps=1,native=base[tid]["success"],mixed_positions=0<framewins<4,any_transfer=n>0,
                          saved_native_loss=n>0 and not base[tid]["success"],lost_by_all=not n and base[tid]["success"],
                          native_limit_earlier=sum(a["steps"]<b["steps"] for a,b in zip(actual,z["framed"])),
                          changed_actions=sum(v is not None for v in z["comparisons"].values()),
                          differing_pairs=sum(v is not None and v["opposite_outcomes"] for v in z["comparisons"].values()))
            for i,r in enumerate(actual): counts[f"placement_{i}"]+=r["success"]
        profiles[panel]=dict(counts=counts,families=changed)
        print("Equal-size translation",panel,dict(counts),flush=True)
    eligible=all(profiles[k]["counts"]["mixed_positions"]>=12 and len(profiles[k]["families"])>=3 for k in ("fit","confirmation"))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),panels=profiles,cases=files,eligible=eligible))


if __name__=="__main__":
    main()
