"""Доказательство вынужденного объезда по успешным этапным поездкам с обязательным сервисом."""
from itertools import product
from pathlib import Path
import sys

from protocol import HERE, course, digest, read
from maze.grid import wave


def proof(folder):
    maps={row["name"]:row for row in course.bank("stage")}
    tape=folder/"stage/rides.json"
    records=read(tape)
    assert len(records)==len(maps)==100
    proven=[]
    required=0
    wins=0
    for r in records:
        row=maps[r["name"]]
        symbols=row.get("required","")
        if row["stage"] not in (4,5) or not symbols:
            continue
        required+=1
        if not r["success"]:
            continue
        wins+=1
        grid=tuple(row["grid"])
        start,finish=(course.locate(grid,ch) for ch in "AB")
        sites={symbol:[(x,y) for y,line in enumerate(grid) for x,ch in enumerate(line) if ch==symbol]
               for symbol in symbols}
        distances={p:{v:d for v,d,_ in wave(grid,[p])} for p in (start,finish,*[p for points in sites.values() for p in points])}
        via=min(sum(distances[a][b] for a,b in zip((start,*chosen),(*chosen,finish)))
                for chosen in product(*(sites[ch] for ch in symbols)))
        without={ch:course.CourseRide(dict(row,grid=[line.replace(ch,".") for line in grid])).shortest for ch in sites}
        ride=course.CourseRide(row)
        for action in r["commands"]:
            ride.step(int(action))
        assert ride.record()==r
        geometric=distances[start][finish]
        proven.append(dict(name=r["name"],required=symbols,visited=r["services"],geometric=geometric,
                geometric_via_required_order=via,feasible=ride.shortest,without_service=without,
                forced_detour=via>geometric and all(v is None for v in without.values()) and r["qualified"],
                steps=r["steps"],commands=r["commands"],bumps=r["bumps"],fuel=row["fuel"],health=row["health"]))
    data=dict(tape=digest(tape),script=digest(Path(__file__)),stage_required=required,stage_required_finishes=wins,
              proven_forced_detours=sum(bool(r["forced_detour"]) for r in proven),successes=proven)
    course.register(folder/"stage/required-detours.json",data)
    print(folder.name,required,wins,data["proven_forced_detours"],[r["name"] for r in proven],flush=True)


if __name__=="__main__":
    for relative in sys.argv[1:]:
        proof(HERE/relative)
