"""Independently re-execute each causal branch from A, including its unaltered real prefix."""
from collections import Counter
import json
from audit_fuel_gradient import Board,Trip
from pack_selection_runs import archive
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put

def main():
    lines=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    facts=Counter();pairs={};paths=[]
    for i in range(1600):
        path=SURVEY/"capacity-causal-data"/f"{i:05}.json";paths.append(path)
        r=json.loads(path.read_bytes());row=json.loads(lines[i]);b=Board(row)
        old=json.loads((SURVEY/"router-trips"/(row["name"]+".0.json")).read_bytes());moves=bytes.fromhex(old["actions"])
        assert r["geometry"]==row["geometry"]==old["geometry"] and old["outcome"]==r["parent"]
        trip=Trip(b)
        for a in moves:trip.step(a)
        assert trip.status==r["parent"]
        facts.update(maps=1,parent_actions=trip.n,any_proposal=int(bool(r["branches"])))
        earlier=set()
        for branch in r["branches"]:
            t=branch["step"];log=bytes.fromhex(branch["actions"]);child=Trip(b)
            assert t not in earlier and log[0]==branch["action"] and moves[t]==branch["own"]!=log[0];earlier.add(t)
            for a in moves[:t]+log:child.step(a)
            assert (child.status,child.n,child.services["R"],child.services["F"])==(
                    branch["outcome"],branch["steps"],branch["repairs"],branch["refuels"])
            k="".join(str(int(x)) for x in branch["truth"]);g=pairs.setdefault(k,Counter())
            g.update(actions=1,rescue=int(trip.status!="SUCCESS" and child.status=="SUCCESS"),
                     loss=int(trip.status=="SUCCESS" and child.status!="SUCCESS"))
            facts.update(branches=1,branch_actions=child.n)
    archive("capacity-causal-training-trips",paths)
    put(SURVEY/"capacity-causal-audit.json",encode(dict(counts=facts,by_true_viability=pairs,simulator=digest(HERE/"verify-wave4/review.py"),
        archive=digest(HERE/"capacity-causal-training-trips.zip"))))
    print(facts,pairs,flush=True)

if __name__=="__main__":main()
