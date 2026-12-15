"""Физическая достижимость и необходимость обслуживания на зарегистрированной сотне dev."""
from collections import Counter
from pathlib import Path

from protocol import DEV, HERE, course, digest, read
from maze.grid import wave


def main():
    anchors=read(HERE/"coverage/through-125.json")
    tapes_by_hash={digest(f):f for f in (HERE/"runs").glob("*/*/dev/rides.json")}
    ever=set()
    for item in anchors["exact_point_set"]:
        tape=read(tapes_by_hash[item["tape"]])
        wins={r["name"] for r in tape if r["status"]=="SUCCESS"}
        assert len(wins)==item["dev"]
        ever.update(wins)
    assert len(ever)==anchors["ever_finished_by_any"]
    leaders={}
    for title,variant in (("distance","family-fixed-r2"),("group","retry-group-gradient")):
        folder=HERE/"runs"/f"grpo-g4-grpo-s95002-{variant}"/"131072"
        assert read(folder/"dev-native-cpu-replay.json")["dev"]==24
        leaders[title]={r["name"] for r in read(folder/"dev/rides.json") if r["status"]=="SUCCESS"}
    totals={}
    needs=Counter()
    for raw in course.assess_rows("dev"):
        row=course.enriched(raw)
        grid=row["grid"]
        start,goal=(course.locate(grid,ch) for ch in "AB")
        geom=next(d for p,d,_ in wave(tuple(grid),[goal]) if p==start)
        assert geom==row["shortest"]
        original=course.CourseRide(row)
        shortest=original.shortest
        def without(symbols):
            translation=str.maketrans({ch:"." for ch in symbols})
            return course.CourseRide(dict(row,grid=[line.translate(translation) for line in grid])).shortest
        if shortest is None:
            category="unreachable"
        else:
            assert shortest>=geom
            off=without("FR")
            assert (off==geom)==(geom<=min(row["fuel"],row["health"]*original.env.health_period))
            if off is not None:
                category="service_optional"
            else:
                category="service_required_on_shortest" if shortest==geom else "service_required_extra_distance"
                f,r=without("F"),without("R")
                kind=("F" if f is None else "")+("R" if r is None else "")
                needs[kind or "either"]+=1
        counts=totals.setdefault(category,Counter())
        counts.update(maps=1,ever_125=row["name"] in ever,
                      distance_leader=row["name"] in leaders["distance"],group_leader=row["name"] in leaders["group"])
    assert sum(c["maps"] for c in totals.values())==100 and sum(c["ever_125"] for c in totals.values())==57
    result=dict(dev_hash=digest(DEV),audit=digest(Path(__file__)),coverage=digest(HERE/"coverage/through-125.json"),
                categories=totals,mandatory_kinds=needs,definition="disabled stations become passable floor; same starting stocks and limits")
    course.register(HERE/"coverage/dev-feasibility-125.json",result)
    print(totals,needs,flush=True)


if __name__=="__main__":
    main()
