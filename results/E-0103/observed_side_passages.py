"""Меняет ли постепенное открытие боковых проходов поведение агента при том же старте и финише."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch
from frontier_data import FOLDER, register_row, shape
from maze.grid import wave
from orientation37_transfer import PARENT
from protocol import HERE, SEED, course, digest, read
from remaining_native_rollouts import BANK
from retry_candidates import rides
from second_policy_attribution import OUT as HELD
from train_policy_drift import network

OUT = HERE/"observed-side-passages"
LEVELS = ("tight","one","three","native")


def sources():
    rows = {k:{r["task_id"]:r for r in read(FOLDER/(f+".json"))["native"]}
            for k,f in (("train","train"),("held","probe"))}
    old = read(BANK/"result.json")["best"]
    groups = defaultdict(list)
    for tid in old:
        groups[rows["train"][tid]["family"]].append(tid)
    ids = sorted(t for family, options in groups.items()
                 for t in random.Random("E103/side-passages/"+family).sample(sorted(options),min(24,len(options))))
    held = {}
    names = {r["name"]:t for t,r in rows["held"].items()}
    for model in read(HELD/"result.json")["outcomes"].values():
        for name, sha in model["files"].items():
            if "/held/" not in name:
                continue
            path = HELD/name
            assert digest(path)==sha
            for ride in read(path):
                if ride["success"]:
                    tid=names[ride["name"]]
                    if tid not in held or (ride["steps"],ride["commands"])<(held[tid]["steps"],held[tid]["commands"]):
                        held[tid]=ride
    return rows,{"train":{t:old[t]["record"] for t in ids},"held":held}


def levels(row,witness):
    env=course.CourseRide(row)
    grid=row["grid"]
    ordinary={(x,y) for y,s in enumerate(grid) for x,t in enumerate(s) if t!="#"}
    support={env.env.position}
    for i,c in enumerate(witness["commands"],1):
        x,y=env.env.position
        assert env.step(int(c))[1]==(i==witness["steps"])
        xx,yy=env.env.position
        support.add((xx,yy))
        if x!=xx and y!=yy:
            support.update(((x,yy),(xx,y)))
    assert env.record()==witness and witness["success"] and support<=ordinary
    stations={p for p in ordinary if grid[p[1]][p[0]] in "FR"}
    # Keep whole off-route components containing a station. This never carves a route to it.
    remaining=ordinary-support
    protected=set()
    while remaining:
        first=remaining.pop()
        comp={first}
        stack=[first]
        while stack:
            x,y=stack.pop()
            neighbors=remaining & {(x-1,y),(x+1,y),(x,y-1),(x,y+1)}
            remaining.difference_update(neighbors)
            comp.update(neighbors)
            stack.extend(neighbors)
        if comp & stations:
            protected.update(comp)
    previous=set()
    result={}
    original_reached={p for p,_,_ in wave(grid,[course.locate(grid,"A")])}&stations
    for radius,label in zip((0,1,3,None),LEVELS,strict=True):
        if radius is None:
            cells=ordinary
            child=row
        else:
            cells=protected | (ordinary & {(x+dx,y+dy) for x,y in support
                               for dx in range(-radius,radius+1) for dy in range(-radius,radius+1)})
            board=["".join(ch if (x,y) in cells else "#" for x,ch in enumerate(line)) for y,line in enumerate(grid)]
            reachable={p:d for p,d,_ in wave(board,[course.locate(board,"A")])}
            assert original_reached==reachable.keys() & stations
            child=register_row(dict(row,name=row["name"]+"-side-"+label,parent=row["name"],grid=board,
                               geometry=shape(board),shortest=reachable[course.locate(board,"B")]))
            assert child and all(child[k]==row[k] for k in ("fuel","health"))
        assert previous<=cells<=ordinary and stations<=cells
        previous=cells
        check=course.CourseRide(child)
        for i,c in enumerate(witness["commands"],1):
            assert check.step(int(c))[1]==(i==witness["steps"])
        r=check.record()
        assert all(r[k]==witness[k] for k in ("commands","steps","status","bumps","refuels","repairs"))
        result[label]=dict(row=child,floors=len(cells),witness=r)
    return result


def main():
    torch.set_num_threads(1)
    rows,witnesses=sources()
    spec=dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              witnesses=digest(BANK/"result.json"),held_witnesses=digest(HELD/"result.json"),source=digest(PARENT/"weights.pt"),
              ids={k:sorted(v) for k,v in witnesses.items()},design="Use up to 24 fixed native parents per family from the "
              "certified 703 training bank. Select held parents separately only by availability of a native winning tape "
              "from four earlier students. Starting position A, original B, stations, stocks, dimensions and physics stay "
              "fixed. In a tight copy keep the cells physically visited on this tape, its necessary diagonal supports, "
              "and intact any four-connected off-route component containing a station. Then undo the new walls within "
              "one and three cells of the tape and finally restore the full native map. Certify the same witness actions "
              "and same reachable service set at each width. Measure ordinary greedy dev37 vs itself on all widths; "
              "original map ability on the selected held subset is conditional. Admit future training only if >=40 train "
              "and >=6 held parents have >=3 distinct sizes, >=10 train tight-only wins beyond native-only wins, and a "
              "net improvement on the held cohort. Record if the feasible length and hence terminal reward calibration "
              "also change. Do not mix any derived topology across splits or pass witness cells to the policy.")
    course.register(OUT/"registration.json",spec)
    forbidden={shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    scores={}
    shapes=defaultdict(set)
    net=network(PARENT/"weights.pt")
    for split in ("held","train"):
        cases={}
        counts=Counter()
        profile=defaultdict(Counter)
        other="train" if split=="held" else "held"
        avoid=forbidden|{r["geometry"] for r in rows[other].values()}
        for tid,w in sorted(witnesses[split].items()):
            if (HERE/"verified-target.json").exists():
                return
            row=rows[split][tid]
            dst=OUT/split/(tid+".json")
            if not dst.exists():
                lv=levels(row,w)
                short=sorted({v["row"]["geometry"] for v in lv.values()} & (avoid|shapes[other]))
                if not short:
                    scored=rides(net,[lv[k]["row"] for k in LEVELS],0.,SEED)
                    for k,v in zip(LEVELS,scored,strict=True):
                        lv[k]["greedy"]=v
                course.register(dst,dict(parent=tid,levels=lv,collision=short))
            entry=read(dst)
            cases[tid]=digest(dst)
            if entry["collision"]:
                counts["excluded"]+=1
                continue
            lv=entry["levels"]
            shapes[split].update(v["row"]["geometry"] for v in lv.values())
            n=len({v["floors"] for v in lv.values()})
            dist=len({v["row"]["feasible_length"] for v in lv.values()})
            passed=[lv[k]["greedy"]["success"] for k in LEVELS]
            counts.update(parents=1,three_sizes=n>=3,all_four=n==4,changed_shortest=dist>1,
                          tight_only=passed[0] and not passed[-1],native_only=passed[-1] and not passed[0])
            for k,v in zip(LEVELS,passed,strict=True):
                profile[k].update(n=1,wins=v)
        scores[split]=dict(counts=counts,profile=profile,cases=cases)
        print("Fixed start/finish and service access",split,dict(counts),{k:v["wins"] for k,v in profile.items()},flush=True)
    train=scores["train"]["counts"]
    held=scores["held"]["counts"]
    eligible=(train["three_sizes"]>=40 and held["three_sizes"]>=6 and train["tight_only"]-train["native_only"]>=10
              and held["tight_only"]>held["native_only"])
    assert shapes["train"].isdisjoint(shapes["held"]|forbidden) and shapes["held"].isdisjoint(forbidden)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=scores,eligible=eligible))


if __name__=="__main__":
    main()
