"""Учебный банк для независимого продвижения каждой геометрии по шести дистанциям."""
from collections import Counter, defaultdict
from pathlib import Path
import random

from frontier_data import BANDS, FOLDER
from geodesic_risk import shortest_routes
from protocol import HERE, course, digest, read

OUT=HERE/"parent-course"
SAFE={"all_safe_service_required","all_safe_no_service_needed"}


def main():
    source=FOLDER/"train.json"
    by_parent=defaultdict(dict)
    for band,pool in read(source).items():
        for row in pool:
            by_parent[row["geometry"]][band]=row
    candidates=defaultdict(list)
    rejected=Counter()
    for geom,pool in sorted(by_parent.items()):
        if set(pool)!=set(BANDS):
            rejected["missing_band"]+=1
            continue
        rows=[pool[b] for b in BANDS]
        if rows[-1]["feasible_length"]<=rows[-2]["feasible_length"]:
            rejected["native_not_farther"]+=1
            continue
        types=[]
        for r in reversed(rows):
            category=shortest_routes(r)
            if category not in SAFE:
                break
            types.append(category)
        if len(types)!=len(BANDS):
            rejected["resource_choice_or_detour"]+=1
            continue
        native=rows[-1]
        assert all(r["fuel"]==native["fuel"] and r["health"]==native["health"] and "train" in r["name"] for r in rows)
        candidates[native["family"]].append(dict(parent=geom,tasks=[r["task_id"] for r in rows],
              lengths=[r["feasible_length"] for r in rows],service=list(reversed(types))))
    assert len(candidates)==10
    width=min(12,min(len(group) for group in candidates.values()))
    assert width>=2
    selected={f:random.Random("E103-independent-frontier/"+f).sample(group,width) for f,group in sorted(candidates.items())}
    ids=[tid for group in selected.values() for case in group for tid in case["tasks"]]
    assert len(ids)==len(set(ids))==len(BANDS)*10*width
    checked={f:len(group) for f,group in sorted(candidates.items())}
    report=dict(train=digest(source),bands=BANDS,width=width,available=checked,rejected=rejected,selected=selected,
                script=digest(Path(__file__)),classification=digest(HERE/"geodesic_risk.py"),
                properties="All geometric shortest paths safe at initial stocks on every selected start. Same family, geometry, goal, stocks across six distances.")
    course.register(OUT/"tasks.json",report)
    print("available",checked,"balanced width",width,"starts",len(ids),"rejected",dict(rejected),flush=True)


if __name__=="__main__":
    main()
