"""Reproduce terminal outcomes and compare each training-only history teacher to wave9."""
from collections import Counter
import json
from audit_initial import Board,Trip
from pack_selection_runs import archive
from prepare_wave3 import HERE,ROOT,digest,encode,put


def main():
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()[:400]
    where=HERE/"survey/remembered-training"
    files=sorted(where.glob("*.json"))
    assert len(files)==len(raw)
    stats={};totals=Counter()
    for src,line in zip(files,raw):
        r=json.loads(line);data=json.loads(src.read_bytes());assert data["geometry"]==r["geometry"]
        board=Board(r);base=data["runs"]["first"]
        previous=json.loads((HERE/"survey/late-opportunity-data"/src.name).read_bytes())["base"]
        assert base["actions"]==previous["actions"] and base["outcome"]==previous["outcome"]
        for mode,run in data["runs"].items():
            trip=Trip(board)
            for a in bytes.fromhex(run["actions"]):trip.step(a)
            measured=trip.verdict()
            assert all(run[n]==measured[n] for n in ("outcome","refuels","repairs","steps"))
            win=run["outcome"]=="SUCCESS";initial=base["outcome"]=="SUCCESS"
            stats.setdefault(mode,Counter()).update(dict(wins=win,rescued=win and not initial,lost=initial and not win,
                changed=run["actions"]!=base["actions"]))
            totals["episodes"]+=1;totals["moves"]+=trip.n
        totals["checked_range_bounds"]+=data["checked"]
        totals["maps"]+=1;totals["best_across_modes"]+=any(t["outcome"]=="SUCCESS" for t in data["runs"].values())
    archive("remembered-training-trips",files)
    put(HERE/"survey/remembered-range-audit.json",encode(dict(totals=totals,scores=stats,
        archive=digest(HERE/"remembered-training-trips.zip"),independent=digest(HERE/"verify-wave4/review.py"),
        teacher=digest(HERE/"survey/remembered_ranges.py"))))
    print(dict(totals),stats,flush=True)


if __name__=="__main__":main()
