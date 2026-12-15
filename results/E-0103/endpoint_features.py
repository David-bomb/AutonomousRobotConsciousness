"""Физические и геометрические различия пар равной длины на учебных картах."""
from collections import Counter
from pathlib import Path
from statistics import median

from endpoint_data import OUT, SIDES
from frontier_data import BANDS
from geodesic_risk import shortest_routes
from protocol import course, digest, read


def main():
    cases=read(OUT/"tasks.json")["parents"]
    bank=read(OUT/"train.json")
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    tapes={side:{r["name"]:r for r in read(OUT/"probe"/side/"rides.json")} for side in SIDES}
    witness=read(OUT/"witness.json")
    totals={}
    for group in cases.values():
        for case in group:
            path=witness[case["native"]]["route"]
            for i,(l,r) in enumerate(zip(case["prefix"],case["suffix"],strict=True)):
                pair=[rows[l],rows[r]]
                n=pair[0]["feasible_length"]
                outcomes=[]
                needs=[]
                for side,row,segment in zip(SIDES,pair,[path[:n],path[-n:]],strict=True):
                    target=totals.setdefault(BANDS[i],{}).setdefault(side,dict(counts=Counter(),turns=[]))
                    c=target["counts"]
                    ride=tapes[side][row["name"]]
                    env=course.CourseRide(row)
                    need=n>min(row["fuel"],row["health"]*env.env.health_period)
                    needs.append(need)
                    kind=shortest_routes(row)
                    assert not kind.startswith("no_safe") and (kind=="all_safe_no_service_needed")== (not need)
                    turns=sum(a!=b for a,b in zip(segment,segment[1:]))
                    target["turns"].append(turns)
                    outcomes.append(ride["success"])
                    c.update(n=1,wins=int(ride["success"]),needs_service=int(need),
                             won_when_service_needed=int(need and ride["success"]),some_shortest_unsafe=int(kind=="some_geodesics_unsafe"))
                assert needs[0]==needs[1]
                winners=totals[BANDS[i]].setdefault("paired",Counter())
                winners["both" if all(outcomes) else "prefix_only" if outcomes[0] else "suffix_only" if outcomes[1] else "neither"]+=1
    for entry in totals.values():
        for side in SIDES:
            stats=entry[side]
            stats["median_witness_turns"]=median(stats.pop("turns"))
    course.register(OUT/"matched-features.json",dict(train=digest(OUT/"train.json"),tapes=digest(OUT/"probe-result.json"),
                    script=digest(Path(__file__)),bands=totals))
    print("d32",totals["d32"],flush=True)


if __name__=="__main__":
    main()
