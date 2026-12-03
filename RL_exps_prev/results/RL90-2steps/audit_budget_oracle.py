"""Verify each complete teacher trajectory and every changed one-step budget witness."""
from collections import Counter
import json

from audit_fuel_gradient import Board, Trip, goal_dist
from pack_selection_runs import archive
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put


def main():
    rows=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    paths=[];totals=[Counter() for _ in range(5)];unique_actions=0
    for i in range(600):
        path=SURVEY/"budget-oracle-trip-data"/f"{i:05}.json";paths.append(path)
        data=json.loads(path.read_bytes());row=json.loads(rows[i])
        assert row["geometry"]==data["geometry"]
        b=Board(row);dist=goal_dist(b);arms=data["arms"]
        old=json.loads((SURVEY/"late-opportunity-data"/path.name).read_bytes())["base"]
        assert all(arms["0"][k]==old[k] for k in ("actions","outcome"))
        before=old["outcome"]=="SUCCESS";groups={}
        for arm,r in arms.items():
            if before and arm in ("1","2","3"):assert r["actions"]==old["actions"] and not r["changes"]
            groups.setdefault(r["actions"],[]).append((int(arm),r))
        for log,parts in groups.items():
            trip=Trip(b);commands=bytes.fromhex(log);unique_actions+=len(commands)
            points={}
            for k,r in parts:
                for event in r["changes"]:points.setdefault(event[0],[]).append((k,event))
            for t,move in enumerate(commands):
                for k,(_,own,new,old_state,new_state) in points.get(t,()):
                    assert new==move and own!=new
                    for a,witness,expected in ((own,old_state,True),(new,new_state,False)):
                        q=b.table[trip.p][a];moved=q!=trip.p
                        f=100 if moved and b.tiles[q]=="F" else trip.f-1
                        h=200 if moved and b.tiles[q]=="R" else 2*trip.h-1
                        fd,rd=b.lengths["F"][q],b.lengths["R"][q]
                        assert witness[:2]==[f,h]
                        sf,sr,g=witness[2:]
                        if k==3:
                            if sf is None:
                                assert sr is None and fd<=f and rd<=h
                                sf,sr=fd,rd
                            assert sf<=fd and sr<=rd
                        else:assert [sf,sr]==[fd,rd]
                        if g is None:
                            assert k in (2,4) and sf<=f and sr<=h
                            g=0 # Exit cost has no effect when both services are within budget.
                        elif k in (1,3):assert g==dist[q]
                        elif k==2:assert g<=dist[q]
                        evaluated=q!=b.goal and (f<=0 or sf>f and g>f or sr>h and g>h)
                        assert evaluated==expected
                        if k in (1,2,3) and expected:
                            assert q!=b.goal and (f<=0 or fd>f and dist[q]>f or rd>h and dist[q]>h)
                trip.step(move)
            for k,r in parts:
                assert trip.status==r["outcome"] and trip.services["F"]==r["refuels"] and trip.services["R"]==r["repairs"]
                win=trip.status=="SUCCESS";changes=len(r["changes"])
                totals[k].update(success=int(win),gain=int(win and not before),loss=int(before and not win),
                                 changed_episodes=int(changes>0),interventions=changes,actions=len(commands))
    archive("budget-oracle-trips",paths)
    report=dict(maps=600,arms=totals,independently_replayed_actions=unique_actions,
                simulator=digest(HERE/"verify-wave4/review.py"),plan=digest(HERE/"budget-oracle-plan.json"),
                source=digest(SURVEY/"budget_oracle_trips.py"),archive=digest(HERE/"budget-oracle-trips.zip"))
    put(SURVEY/"budget-oracle-audit.json",encode(report))
    print(unique_actions,[dict(x) for x in totals],flush=True)


if __name__=="__main__":
    main()
