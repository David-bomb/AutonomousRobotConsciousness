"""Проверить пары одинаковой длины с новым общим финишем на каждой учебной геометрии."""
from collections import Counter, defaultdict
from pathlib import Path
import random

from detour_pairs import OUT as ORIGINAL, pair
from frontier_data import FOLDER, shape
from protocol import HERE, course, digest, read

OUT=HERE/"detour-varied-goals"
BAND="d16"
GOALS=8


def example(row):
    gx,gy=course.locate(row["grid"],"B")
    places=[(x,y) for y,line in enumerate(row["grid"]) for x,c in enumerate(line) if c=="."]
    prng=random.Random("E103-equal-distance-goal/"+row["geometry"])
    for j,(x,y) in enumerate(prng.sample(places,min(len(places),GOALS))):
        grid=[list(line) for line in row["grid"]]
        grid[gy][gx]="."
        grid[y][x]="B"
        base=dict(row,grid=["".join(line) for line in grid],name=f"{row['name']}-outward-goal-{j}")
        p=pair(base,BAND)
        if p is not None: return dict(new_goal=(x,y),trial=j+1,**p)
    return None


def main():
    old=read(ORIGINAL/"pairs.json")
    assert old["selected"] is None and old["stats"]["probe-d16"]["parents"]<8
    spec=dict(driver=digest(Path(__file__)),unchanged_match=digest(HERE/"detour_pairs.py"),previous=digest(ORIGINAL/"pairs.json"),
              train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),band=BAND,goals=GOALS,
              design="The original fixed-finish bank gave only two eligible held geometries. On each train and held geometry independently, sample up to eight ordinary cells uniformly without replacement, using a fixed seed from geometry only, as candidate common goals. Keep the first goal admitting the original exact pair conditions. One pair per parent. Same new B, original stocks, walls and services for both variants; initial geometric and feasible length and initial coordinate displacement match exactly. Do not query either policy during construction. Preserve and report the negative fixed-goal bank.",
              gate="Require >=72 training geometries in >=4 families and >=8 distinct held geometries in >=3 families. Compare the frozen 34 model on both tasks of every pair. Open a curriculum comparison only if outward completion rate trails flat by >=10 points on training and is no greater on held.")
    course.register(OUT/"data-registration.json",spec)
    sets={}
    parents={}
    stats={}
    for split in ("train","probe"):
        original=read(FOLDER/(split+".json"))["native"]
        pools=defaultdict(list)
        table={}
        c=Counter()
        for row in sorted(original,key=lambda r:r["task_id"]):
            if (HERE/"verified-target.json").exists(): return
            tid=row["task_id"]
            file=OUT/split/(tid+".json")
            if not file.exists(): course.register(file,dict(task=tid,pair=example(row)))
            p=read(file)["pair"]
            if p is None: continue
            table[tid]={}
            for k in ("flat","outward"):
                v=p[k]["row"]
                assert shape(v["grid"])==row["geometry"] and v["fuel"]==row["fuel"] and v["health"]==row["health"]
                assert course.locate(v["grid"],"B")==tuple(p["new_goal"]) and v["feasible_length"]==p["length"]
                assert (p[k]["uphill"]>0)==(k=="outward")
                ax,ay=course.locate(v["grid"],"A")
                gx,gy=p["new_goal"]
                assert max(abs(ax-gx),abs(ay-gy))==p["radius"]
                pools[k].append(v)
                table[tid][k]=v["task_id"]
            c.update(parents=1,heading_matched=p["heading_matched"],goal_trials=p["trial"])
            c["family-"+row["family"]]+=1
        sets[split]={x["task_id"] for group in pools.values() for x in group}
        assert len(sets[split])==2*len(table)
        parents[split]=table
        stats[split]=c
        course.register(OUT/(split+".json"),pools)
    assert sets["train"].isdisjoint(sets["probe"])
    gate=stats["train"]["parents"]>=72 and stats["probe"]["parents"]>=8 and sum(k.startswith("family-") for k in stats["train"])>=4 and sum(k.startswith("family-") for k in stats["probe"])>=3
    course.register(OUT/"pairs.json",dict(registration=digest(OUT/"data-registration.json"),parents=parents,stats=stats,
                     train=digest(OUT/"train.json"),probe=digest(OUT/"probe.json"),eligible=gate))
    print("New common finishes",stats,gate,flush=True)


if __name__=="__main__":
    main()
