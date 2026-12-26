"""Определить, где на учебной лестнице впервые требуется удаляться от цели."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import torch

from achieved34_train import OUT as CAL
from archive_achieved_peak import PARENT
from frontier_data import BANDS, FOLDER
from maze.grid import destination, wave
from maze.interface import Move
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides

OUT=HERE/"detour-difficulty"


@lru_cache(maxsize=128)
def geometry(grid,goal):
    distance={p:d for p,d,_ in wave(grid,[goal])}
    displacement={p:max(abs(p[0]-goal[0]),abs(p[1]-goal[1])) for p in distance}
    cost={goal:0}
    for p,d in sorted(distance.items(),key=lambda item:item[1]):
        if not d: continue
        choices=[v for m in Move if (v:=destination(grid,p,m)) is not None and distance.get(v)==d-1]
        assert choices
        cost[p]=min(int(displacement[v]>displacement[p])+cost[v] for v in choices)
    return distance,cost


def features(row):
    a=course.locate(row["grid"],"A")
    b=course.locate(row["grid"],"B")
    grid=tuple(line.replace("A",".") for line in row["grid"])
    d,cost=geometry(grid,b)
    return dict(geometric=d[a],uphill=cost[a],native_shortest=row["feasible_length"],
                extra_stock=row["feasible_length"]>d[a])


def main():
    torch.set_num_threads(1)
    weights=PARENT/"weights.pt"
    spec=dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),probe=digest(FOLDER/"probe.json"),
              donor=digest(weights),calibration=digest(CAL/"result.json"),bands=BANDS,
              design="Audit all six registered distance stages for the native online34 model separately on released train and 40 held geometries. For each start compute the minimum number of steps increasing public Chebyshev displacement to goal over all geometrically shortest paths, using shortest-path DAG dynamic programming only to label map difficulty. Report greedy physical outcomes by family, distance and required increases (0,1,>=2). Where stock makes paths longer keep a separate class. No optimal command, full grid or difficulty enters the policy input.",
              rule="If at any distance 5..32 both the zero-increase and positive-increase train strata on geometrically feasible paths have >=40 examples and their native completion rates differ by >=15 percentage points with positive-increase worse, design equal-distance native map pairs and a course on the missed detour skill.")
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    all_counts={}
    terms={}
    for split in ("train","probe"):
        banks=read(FOLDER/(split+".json"))
        native={r["name"]:r for r in read(HERE/"achieved34-profile/held34.json")} if split=="probe" else None
        for band in BANDS:
            counts=defaultdict(Counter)
            rows=sorted(banks[band],key=lambda r:(r["geometry"],r["name"]))
            details=[]
            for j in range(0,len(rows),20):
                if (HERE/"verified-target.json").exists(): return
                chunk=rows[j:j+20]
                path=OUT/split/band/f"{j:04d}.json"
                if not path.exists():
                    if band=="native":
                        rs=[native[r["name"]] if native is not None else read(CAL/"cases"/(r["task_id"]+".json"))["greedy"] for r in chunk]
                    else: rs=rides(net,chunk,0.,SEED)
                    course.register(path,rs)
                records=read(path)
                assert [r["name"] for r in records]==[r["name"] for r in chunk]
                for row,rec in zip(chunk,records,strict=True):
                    f=features(row)
                    g="stock-longer" if f["extra_stock"] else str(min(2,f["uphill"]))
                    for cat in ("all","difficulty-"+g,"family-"+row["family"],row["family"]+"/"+g):
                        counts[cat].update(maps=1,wins=rec["success"],bumps=rec["bumps"],commands=rec["steps"])
                    details.append(dict(task=row["task_id"],geometry=row["geometry"],family=row["family"],wins=rec["success"],**f))
            all_counts[split+"-"+band]=counts
            course.register(OUT/split/(band+"-features.json"),details)
            if split=="train" and band in ("d8","d16","d32"):
                left=counts["difficulty-0"]
                right=counts["difficulty-1"]+counts["difficulty-2"]
                diff=left["wins"]/max(1,left["maps"])-right["wins"]/max(1,right["maps"])
                terms[band]=dict(zero=left,positive=right,difference=diff,eligible=min(left["maps"],right["maps"])>=40 and diff>=.15)
    gate=any(v["eligible"] for v in terms.values())
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=all_counts,comparisons=terms,eligible=gate))
    print("Distance vs outward movements",{k:(v["zero"]["wins"],v["zero"]["maps"],v["positive"]["wins"],v["positive"]["maps"],round(v["difference"],3)) for k,v in terms.items()},gate,flush=True)


if __name__=="__main__":
    main()
