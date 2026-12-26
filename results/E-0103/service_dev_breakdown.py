"""Дополнительные показатели dev E-0018 по существующим лентам. Только анализ, без отбора."""
from collections import Counter
import json
from pathlib import Path

from protocol import DEV, HERE, course, digest, read
from service_achieved_goals import geodesic_arrivals

OUT=HERE/"service-analysis-20261213"
FIRST="2026-12-12T22:57:13.274260+00:00"


def definitions():
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    maps={}
    for x in course.assess_rows("dev"):
        row=course.enriched(x)
        distances,reach=geodesic_arrivals(row)
        ride=course.CourseRide(row)
        goal=ride.env.level.goal
        d=distances[goal]
        assert d==row["shortest"] and (goal in reach)==(ride.shortest==d)
        # Финиш на последней единице засчитывается. Отключение услуг сохраняет проходимость станций.
        optional=d<=min(row["fuel"],row["health"]*ride.env.health_period)
        disabled=dict(row,grid=[s.replace("F",".").replace("R",".") for s in row["grid"]])
        assert (course.CourseRide(disabled).shortest==d)==optional
        kind="optional" if optional else ("on_path" if goal in reach else "detour")
        maps[row["name"]]=dict(kind=kind,geometric=d,feasible=ride.shortest)
    assert len(maps)==100
    return dict(dev=digest(DEV),analysis=digest(Path(__file__)),categories=Counter(x["kind"] for x in maps.values()),maps=maps)


def folders():
    for path in read(HERE/"service-stage/design.json")["donors"].values():
        yield HERE/path
    yield HERE/"elite-initialization/models/warm/8192"
    for b in (12288,16384,24576,32768):
        yield HERE/"achieved-elite/achieved-more/models/warm"/str(b)
    for b in (4096,16384,65536,131072):
        yield HERE/"runs/grpo-g4-selected-source-synthesis-s95002-elite-transfer"/str(b)
    for root in (HERE,HERE/"service-skills-v1"):
        events=root/"events.jsonl"
        if not events.exists(): continue
        with events.open(encoding="utf-8") as f:
            for line in f:
                if not line.endswith("\n"): continue
                ev=json.loads(line)
                if ev["time"]<FIRST or ev["event"] not in ("measured","elite-donor-measured"): continue
                stem=Path(ev["folder"])
                if stem.parts[0] not in ("service-positive-preparation","runs"): continue
                assert not stem.is_absolute() and ".." not in stem.parts
                yield root/stem


def details(maps,folder):
    summary=read(folder/"summary.json")
    path=folder/"dev/rides.json"
    records=read(path)
    assert len(records)==100 and {z["name"] for z in records}==set(maps)
    assert digest(folder/"weights.pt")==summary["weights"]
    cats={k:Counter() for k in ("optional","on_path","detour")}
    wins=[]
    for z in records:
        meta=maps[z["name"]]
        assert meta["feasible"]==z["shortest"] and z["success"]==(z["status"]=="SUCCESS")
        assert len(z["commands"])==z["steps"]
        cats[meta["kind"]].update(n=1,wins=z["success"],visited=int(bool(z["services"])),
                                  shortest=int(z["success"] and z["steps"]==z["shortest"]))
        if z["success"]:
            assert z["steps"]>=z["shortest"] and (z["services"] or meta["kind"]=="optional")
            wins.append(z["name"])
    assert len(wins)==summary["dev"]
    return dict(weights=summary["weights"],tape=digest(path),dev=len(wins),categories=cats,wins=sorted(wins))


def main():
    OUT.mkdir(exist_ok=True)
    spec=definitions()
    course.register(OUT/"definitions.json",spec)
    reports={folder.relative_to(HERE).as_posix():details(spec["maps"],folder) for folder in dict.fromkeys(folders())}
    course.register(OUT/f"dev-{len(reports):04d}.json",dict(bank=digest(OUT/"definitions.json"),points=reports))
    print(len(reports),spec["categories"])
    for name,p in list(reports.items())[-6:]:
        print(name,p["dev"],[k["wins"] for k in p["categories"].values()])


if __name__=="__main__":
    main()
