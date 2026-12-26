"""Проверка, лежат ли учебные старты разной глубины на одной кратчайшей геометрической дороге."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from frontier_data import BANDS, FOLDER
from maze.grid import wave
from protocol import course, digest, read


def distances(grid,point):
    return {p:d for p,d,_ in wave(grid,[point])}


def inspect(banks):
    by_geometry=defaultdict(dict)
    for band,rows in banks.items():
        for row in rows:
            assert band not in by_geometry[row["geometry"]]
            by_geometry[row["geometry"]][band]=row
    gaps=defaultdict(list)
    totals=defaultdict(Counter)
    paired=defaultdict(Counter)
    cases={}
    for geom,rows in by_geometry.items():
        if "native" not in rows:
            continue
        row=rows["native"]
        grid=tuple(row["grid"])
        start,goal=(course.locate(grid,ch) for ch in "AB")
        a_dist=distances(grid,start)
        b_dist=distances(grid,goal)
        base=b_dist[start]
        starts={band:course.locate(r["grid"],"A") for band,r in rows.items()}
        cases[geom]={}
        for band,p in starts.items():
            if band=="native":
                continue
            assert b_dist[p]==rows[band]["shortest"] and course.locate(rows[band]["grid"],"B")==goal
            excess=a_dist[p]+b_dist[p]-base
            assert excess>=0
            c=totals[band]
            c.update(tasks=1, on_geodesic=int(excess==0),geodesic_feasible=int(base==row["feasible_length"]),
                     on_geodesic_when_feasible=int(excess==0 and base==row["feasible_length"]))
            gaps[band].append(excess)
            cases[geom][band]=excess
        for inner,outer in zip(BANDS,BANDS[1:]):
            if inner not in starts or outer not in starts:
                continue
            p,q=starts[inner],starts[outer]
            detour=(a_dist if outer=="native" else distances(grid,q))[p]+b_dist[p]-b_dist[q]
            assert detour>=0
            paired[f"{inner}-{outer}"].update(tasks=1,nested=int(detour==0),same_cell=int(p==q))
    return dict(by_band={band:dict(**counts,median_extra_geometric_steps=median(gaps[band])) for band,counts in totals.items()},
                adjacent_pairs=paired,extra_by_parent=cases)


def main():
    report={}
    for subset in ("train","probe"):
        file=FOLDER/(subset+".json")
        report[subset]=dict(source=digest(file),**inspect(read(file)))
        print(subset,report[subset]["by_band"],report[subset]["adjacent_pairs"],flush=True)
    course.register(FOLDER/"route-continuity.json",dict(script=digest(Path(__file__)),splits=report))


if __name__=="__main__":
    main()
