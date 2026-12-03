"""Replay all early teacher intervals independently from the real initial conditions."""
from collections import Counter
import json
import sys
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
from pack_training_evidence import pack
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def main():
    expected=[p.name for p in (SURVEY/"late-sequence-data").glob("*.json") if not json.loads(p.read_bytes())["late"]]
    folder=SURVEY/"early-sequence-data"
    assert sorted(expected)==sorted(p.name for p in folder.glob("*.json"))
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    counts=Counter();groups={};actions=0;episodes=0
    for name in expected:
        data=json.loads((folder/name).read_bytes());row=json.loads(raw[data["index"]])
        assert data["geometry"]==row["geometry"]
        board=Board(row);prefix=bytes.fromhex(data["prefix"])
        for k,result in data["runs"].items():
            trip=Trip(board);moves=prefix+bytes.fromhex(result["actions"])
            for a in moves:
                assert trip.status=="RUNNING"
                trip.step(a)
            assert trip.status==result["outcome"]
            episodes+=1;actions+=len(moves);win=trip.status=="SUCCESS"
            counts[k]+=win
            groups.setdefault(data["stage"] or "before-any",Counter())[k]+=win
    pack("early-recovery-routes",[("survey/early-sequence-data","*.json",len(expected))])
    put(SURVEY/"early-recovery-audit.json",encode(dict(maps=len(expected),episodes=episodes,actions=actions,
        wins=counts,stage=groups,physics=digest(HERE/"verify-wave4/review.py"),archive=digest(HERE/"early-recovery-routes.zip"))))
    print(len(expected),actions,counts,flush=True)


if __name__=="__main__":main()
