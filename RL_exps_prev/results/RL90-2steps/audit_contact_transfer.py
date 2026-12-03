"""Rebuild every paired contact-transfer outcome with the second physical simulator."""
from collections import Counter
import json

from audit_fuel_gradient import Board,Trip
from bank_exclusions import extra,fingerprints
from pack_selection_runs import archive
from prepare_wave3 import HERE,ROOT,digest,encode,put


def main():
    spec=HERE/"wave53-candidates.json"
    decisions=json.loads((HERE/"wave53-decision.json").read_bytes())
    assert decisions["registration"]==digest(spec)
    exclusion,sources=extra()
    for parent in (HERE.parent/"diplom-rl90-directions/family-mandatory-test",HERE/"directions/family-mandatory-test"):
        if parent.is_dir():
            for p in sorted(parent.glob("*-maps.jsonl")):
                keys=fingerprints(p)
                exclusion.update(keys);sources["family-mandatory/"+p.name]=dict(count=len(keys),sha256=digest(p))
            break
    original={r["geometry"]:r["actions"] for r in map(json.loads,(HERE/"first-central/first/dev.jsonl").read_bytes().splitlines())}
    summary={};files=[]
    for k in ("dev","1","2","3","4"):
        file=ROOT/"results/E-0016/data/dev.jsonl" if k=="dev" else HERE/f"transfer-banks-53/block-{k}.jsonl"
        raw=[json.loads(line) for line in file.read_bytes().splitlines()];assert len(raw)==100
        if k!="dev":
            ids={row["geometry"] for row in raw};assert len(ids)==100 and not ids.intersection(exclusion)
            exclusion.update(ids)
        counts=Counter();steps=0
        for row in raw:
            p=HERE/"transfer-runs-53"/k/(row["name"]+".json");files.append(p)
            data=json.loads(p.read_bytes())
            assert data["geometry"]==row["geometry"] and data["registration"]==digest(spec)
            b=Board(row);wins=[]
            for mode in ("first","contact"):
                r=data["runs"][mode];trip=Trip(b);moves=bytes.fromhex(r["actions"])
                if k=="dev" and mode=="first":assert original[row["geometry"]]==r["actions"]
                for a in moves:trip.step(a)
                assert len(moves)==trip.n==r["steps"] and trip.status==r["outcome"]
                assert trip.services["F"]==r["refuels"] and trip.services["R"]==r["repairs"]
                wins.append(trip.status=="SUCCESS");steps+=trip.n
            counts.update(first=int(wins[0]),candidate=int(wins[1]),rescued=int(wins[1] and not wins[0]),
                          lost=int(wins[0] and not wins[1]))
        assert dict(counts)==decisions["scores"][k]
        summary[k]=dict(counts,physical_actions=steps)
    archive("transfer-runs-53",files)
    put(HERE/"wave53-transfer-replay.json",encode(dict(groups=summary,dev_baseline_exact=100,additional_source_checks=sources,
        simulator=digest(HERE/"verify-wave4/review.py"),archive=digest(HERE/"transfer-runs-53.zip"),
        decision=digest(HERE/"wave53-decision.json"))))
    print(summary,flush=True)


if __name__=="__main__":main()
