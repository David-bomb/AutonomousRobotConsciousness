"""Locate certified overrides in the training trips and check their actual remaining paths."""
import json
import sys
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES
from late_opportunities import teacher

def main():
    folder=HERE/"joint-safe-trials";data=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    examples=[]
    for path in sorted(folder.glob("[0-9][0-9][0-9][0-9].json")):
        r=json.loads(path.read_bytes())
        if not r["changes"]:continue
        row=json.loads(data[r["index"]]);b=Board(row);env=env_for(row);trip=Trip(b);advisor=teacher.Teacher(env.level)
        changes={t:(o,a) for t,o,a in r["changes"]};raw=bytes.fromhex(r["actions"])
        for j,a in enumerate(raw):
            if j in changes:
                own,actual=changes[j];v=env.view;allowed=advisor.scores(env)<teacher.INF
                d=b.lengths["F"];after=d[b.table[trip.p][own]]
                assert not trip.services["F"] and actual==a and after>trip.f-1 and not allowed[own]
                examples.append(dict(index=r["index"],step=j,fuel=trip.f,health=trip.h,station_distance=v.fuel_distance,
                    parent=own,alternative=a,parent_next_F=after,alternative_next_F=d[b.table[trip.p][a]],
                    viable=[int(i) for i,ok in enumerate(allowed) if ok],parent_outcome=r["parent"],alternative_outcome=r["outcome"]))
            env.step(MOVES[a]);trip.step(a)
    put(folder/"certificate-audit.json",encode(dict(examples=examples,decision=digest(folder/"decision.json"))))
    print(examples,flush=True)

if __name__=="__main__":main()
