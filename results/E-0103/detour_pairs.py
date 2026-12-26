"""Подобрать карты равной длины с разной необходимостью отойти от цели."""
from collections import Counter, defaultdict
from pathlib import Path
import random

from detour_difficulty import OUT as PROFILE, geometry
from frontier_data import FOLDER, register_row, shape
from maze.grid import destination
from maze.interface import Move
from protocol import HERE, course, digest, read

OUT=HERE/"detour-pairs"
LIMITS={"d8":(5,8),"d16":(9,16),"d32":(17,32)}


def moved(row,pos,length,key):
    board=[list(line) for line in row["grid"]]
    ax,ay=course.locate(row["grid"],"A")
    x,y=pos
    assert board[y][x]=="."
    board[ay][ax]="."
    board[y][x]="A"
    variant=register_row(dict(row,name=f"{row['name']}-outward-{key}",grid=["".join(line) for line in board],
                              shortest=length,parent=row["name"]))
    return variant if variant is not None and variant["feasible_length"]==length else None


def pair(row,band):
    grid=tuple(line.replace("A",".") for line in row["grid"])
    goal=course.locate(row["grid"],"B")
    distances,cost=geometry(grid,goal)
    rng=random.Random("E103-uphill/"+row["geometry"]+"/"+band)
    by=defaultdict(lambda:{0:[],1:[]})
    lo,hi=LIMITS[band]
    dirs={m.value:m for m in Move}
    for (x,y),d in distances.items():
        if not lo<=d<=hi or row["grid"][y][x]!=".": continue
        dx,dy=goal[0]-x,goal[1]-y
        direct=max(abs(dx),abs(dy))
        heading=((dx>0)-(dx<0),(dy>0)-(dy<0))
        blocked=destination(grid,(x,y),dirs[heading]) is None
        by[d,direct][int(cost[x,y]>0)].append(((x,y),blocked))
    possible=[k for k,v in by.items() if v[0] and v[1]]
    rng.shuffle(possible)
    for length,radius in possible:
        groups=by[length,radius]
        for group in groups.values(): rng.shuffle(group)
        # Match the first heading's legality where possible, retaining the exact
        # required physical length and coordinate displacement in all pairs.
        for blocked in (False,True,None):
            result={}
            for i,label in enumerate(("flat","outward")):
                options=groups[i] if blocked is None else [(p,b) for p,b in groups[i] if b==blocked]
                for pos,b in options:
                    candidate=moved(row,pos,length,band+"-"+label)
                    if candidate is not None:
                        result[label]=dict(row=candidate,uphill=cost[pos],position=pos,blocked=b)
                        break
                if label not in result: break
            if len(result)==2:
                return dict(radius=radius,length=length,heading_matched=result["flat"]["blocked"]==result["outward"]["blocked"],**result)
    return None


def main():
    report=read(PROFILE/"result.json")
    assert report["eligible"] and (PROFILE/"check.json").exists()
    bands=[b for b,v in report["comparisons"].items() if v["eligible"]]
    spec=dict(driver=digest(Path(__file__)),profile=digest(PROFILE/"result.json"),verified=digest(PROFILE/"check.json"),
              train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),bands=bands,
              design="For each original parent in each qualifying 5..32 difficulty band, vary only the start A. Keep original B, walls, services and stocks. Choose two ordinary starting cells with equal geometric distance, equal shortest physically feasible length and equal initial public Chebyshev displacement. In the first variant a shortest geometric route exists without a step increasing that displacement, in the second every such route includes an increase. Match immediate goal-heading legality when possible at the selected length/radius. This is a geometric minimum, not a promise that a longer route cannot avoid the increase. No direction or path given to the learner.",
              rule="Take the most populated qualifying band with >=72 matched train parents and >=8 on previously held geometries, covering >=4 train families. Compare real online curricula on those same parents and verify actual skill progression on the held pairs, before reusing the course beyond the first budgets.")
    course.register(OUT/"data-registration.json",spec)
    emitted={}
    plans={}
    stats={}
    for split,label in (("train","train"),("probe","probe")):
        source=read(FOLDER/(split+".json"))["native"]
        banks=defaultdict(list)
        parent_ids={}
        for band in bands:
            pairs={}
            counts=Counter()
            for row in sorted(source,key=lambda r:r["task_id"]):
                if (HERE/"verified-target.json").exists(): return
                tid=row["task_id"]
                file=OUT/split/band/(tid+".json")
                if not file.exists(): course.register(file,dict(task=tid,pair=pair(row,band)))
                p=read(file)["pair"]
                if p is None: continue
                assert p["flat"]["uphill"]==0 and p["outward"]["uphill"]>0
                ids={}
                for kind in ("flat","outward"):
                    x=p[kind]["row"]
                    assert x["geometry"]==row["geometry"]==shape(x["grid"]) and x["feasible_length"]==p["length"]
                    assert x["fuel"]==row["fuel"] and x["health"]==row["health"] and course.locate(x["grid"],"B")==course.locate(row["grid"],"B")
                    banks[band+"-"+kind].append(x)
                    ids[kind]=x["task_id"]
                pairs[tid]=ids
                counts.update(parents=1,heading_matched=p["heading_matched"])
                counts["family-"+row["family"]]+=1
            parent_ids[band]=pairs
            stats[label+"-"+band]=counts
        emitted[split]={x["task_id"] for group in banks.values() for x in group}
        plans[split]=parent_ids
        course.register(OUT/(split+".json"),banks)
    assert emitted["train"].isdisjoint(emitted["probe"])
    eligible=[b for b in bands if stats["train-"+b]["parents"]>=72 and stats["probe-"+b]["parents"]>=8
              and sum(k.startswith("family-") for k in stats["train-"+b])>=4]
    selected=max(eligible,key=lambda b:stats["train-"+b]["parents"],default=None)
    course.register(OUT/"pairs.json",dict(registration=digest(OUT/"data-registration.json"),plans=plans,stats=stats,
                     train=digest(OUT/"train.json"),probe=digest(OUT/"probe.json"),selected=selected))
    print("Matched distance and displacement",stats,selected,flush=True)


if __name__=="__main__":
    main()
