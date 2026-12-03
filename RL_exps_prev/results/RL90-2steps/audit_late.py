"""Independently replay every parent and alternate late suffix in the training diagnostic."""
from collections import Counter
from copy import copy
import json
import sys
from prepare_wave3 import HERE,ROOT,digest,encode,put
from pack_training_evidence import pack

sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def branch(before,actions,expected):
    t=copy(before)
    t.services=before.services.copy()
    t.first=before.first.copy()
    move=bytes.fromhex(actions)
    for a in move:t.step(a)
    assert t.verdict()["outcome"]==expected
    return len(move)


def main():
    folder=HERE/"survey"
    files=sorted((folder/"late-opportunity-data").glob("*.json"))
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    seq=json.loads((folder/"late-sequences.json").read_bytes())
    assert len(files)==seq["geometries"]==600
    counts=Counter()
    totals=Counter()
    for i,path in enumerate(files):
        r=json.loads(path.read_bytes())
        row=json.loads(raw[i])
        assert r["index"]==i and r["geometry"]==row["geometry"]
        t=Trip(Board(row))
        parent=r["base"]
        actions=bytes.fromhex(parent["actions"])
        forks={f["step"]:f for f in r["forks"]}
        end=folder/"late-sequence-data"/path.name
        macro=json.loads(end.read_bytes()) if end.exists() else None
        changed=False
        for j,a in enumerate(actions):
            if j in forks:
                f=forks[j]
                assert a==f["chosen"]
                results=[]
                for k,rec in f["branches"].items():
                    assert bytes.fromhex(rec["actions"])[0]==int(k)
                    counts["alternate_moves"]+=branch(t,rec["actions"],rec["outcome"])
                    counts["alternatives"]+=1
                    results.append(rec["outcome"]=="SUCCESS")
                counts["forks"]+=1
                counts["mixed"]+=any(results) and not all(results)
                changed|=any(results) and not all(results)
            if macro and macro["step"]==j and macro["late"]:
                for k,rec in macro["branches"].items():
                    counts["macro_moves"]+=branch(t,rec["actions"],rec["outcome"])
                    counts["macro_episodes"]+=1
                    totals[k]+=int(rec["outcome"]=="SUCCESS")
            t.step(a)
        assert t.verdict()["outcome"]==parent["outcome"]
        counts["parent_moves"]+=len(actions)
        counts["parent_finishes"]+=parent["outcome"]=="SUCCESS"
        if changed:counts["map_loss" if parent["outcome"]=="SUCCESS" else "map_gain"]+=1
    assert dict(totals)==seq["physical_finishes"],totals
    pack("late-physical-routes",[("survey/late-opportunity-data","*.json",600),
                                ("survey/late-sequence-data","*.json",seq["failures_with_first_loss"])])
    outcome=dict(geometries=len(files),counts=counts,macro=totals,source=digest(HERE/"verify-wave4/review.py"),
                 archive=digest(HERE/"late-physical-routes.zip"))
    put(folder/"late-physical-audit.json",encode(outcome))
    print(outcome,flush=True)


if __name__=="__main__":main()
