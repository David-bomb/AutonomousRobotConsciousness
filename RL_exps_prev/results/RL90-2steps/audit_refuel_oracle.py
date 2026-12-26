"""Independently verify full travel, compulsory stop and each strict one-step veto."""
from collections import Counter
import json

from audit_fuel_gradient import Board, Trip, goal_dist
from pack_selection_runs import archive
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put


def main():
    rows=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    files=[]
    totals=[Counter() for _ in range(5)]
    unique=0
    for i in range(600):
        path=SURVEY/"first-refuel-oracle-trips"/f"{i:05}.json"
        data=json.loads(path.read_bytes())
        files.append(path)
        row=json.loads(rows[i])
        b=Board(row)
        goals=goal_dist(b)
        assert data["geometry"]==row["geometry"] and goals[b.start]>row["fuel"]
        original=json.loads((SURVEY/"late-opportunity-data"/path.name).read_bytes())["base"]
        arms=data["arms"]
        assert all(arms["0"][k]==original[k] for k in ("actions","outcome"))
        before=original["outcome"]=="SUCCESS"
        groups={}
        for k,r in arms.items():
            if before and k in ("1","2","4"):
                assert r["actions"]==original["actions"] and not r["changes"]
            groups.setdefault(r["actions"],[]).append((int(k),r))
        for log,parts in groups.items():
            trip=Trip(b)
            moves=bytes.fromhex(log)
            unique+=len(moves)
            events={}
            for k,r in parts:
                for change in r["changes"]:
                    events.setdefault(change[0],[]).append((k,change))
            for t,move in enumerate(moves):
                for k,(_,own,new,f,fd,old_d,new_d,certified_exit) in events.get(t,()):
                    field=b.lengths["F"]
                    assert move==new and own!=new and trip.f==f and field[trip.p]==fd
                    assert old_d==field[b.table[trip.p][own]] and new_d==field[b.table[trip.p][new]]
                    assert f-fd in (0,1) and goals[trip.p]>f and (certified_exit or not trip.services["F"])
                    assert k!=1 or certified_exit
                    assert new_d<=f-1 and b.table[trip.p][new]!=trip.p
                    if k==3:
                        assert old_d>=fd and new_d<fd
                    else:
                        assert old_d>f-1 and goals[b.table[trip.p][own]]>f-1
                    if k==4:
                        assert new_d<fd
                trip.step(move)
            for k,r in parts:
                assert trip.status==r["outcome"] and trip.services["F"]==r["refuels"] and trip.services["R"]==r["repairs"]
                success=trip.status=="SUCCESS"
                totals[k].update(success=int(success),gain=int(success and not before),loss=int(before and not success),
                                 actions=len(moves),interventions=len(r["changes"]),changed=int(bool(r["changes"])))
    archive("first-refuel-oracle-trips",files)
    report=dict(maps=600,arms=totals,unique_actions_replayed=unique,
                simulator=digest(HERE/"verify-wave4/review.py"),plan=digest(HERE/"first-refuel-plan.json"),
                archive=digest(HERE/"first-refuel-oracle-trips.zip"))
    put(SURVEY/"first-refuel-oracle-audit.json",encode(report))
    print(unique,[dict(a) for a in totals],flush=True)


if __name__=="__main__":
    main()
