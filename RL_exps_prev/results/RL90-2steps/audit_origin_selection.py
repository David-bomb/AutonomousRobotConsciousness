"""Independently replay each distinct physical path and retain all training configurations."""
from collections import Counter
import json
from audit_fuel_gradient import Board,Trip
from pack_selection_runs import archive
from origin_selection import OUT,configurations,rows
from prepare_wave3 import HERE,encode,put,digest

def main():
    selected=json.loads((OUT/"selection.json").read_bytes())
    stages=["fit","pick"]+(["1","2"] if selected["winner"] is not None else [])
    metrics={};files=[OUT/"fit.json",OUT/"selection.json"]
    for stage in stages:
        ids=configurations(stage);stats=Counter()
        for row in rows(stage):
            b=Board(row);logs={}
            for k in ids:
                path=OUT/stage/(row["name"]+f".{k}.json");r=json.loads(path.read_bytes());files.append(path)
                assert row["geometry"]==r["geometry"] and r["config"]==k
                logs.setdefault(r["actions"],[]).append(r)
            stats["maps"]+=1
            for log,runs in logs.items():
                trip=Trip(b);moves=bytes.fromhex(log)
                for a in moves:trip.step(a)
                verdict=trip.verdict()
                for r in runs:
                    assert all(r[k]==verdict[k] for k in ("outcome","steps","refuels","repairs"))
                stats.update(unique_actions=len(moves),logged_actions=len(moves)*len(runs),episodes=len(runs))
        metrics[stage]=dict(stats)
        if stage in ("1","2"):files.append(OUT/f"hold-{stage}.json")
    archive("origin-selection-trips",files)
    put(OUT/"audit.json",encode(dict(stages=metrics,winner=selected["winner"],archive=digest(HERE/"origin-selection-trips.zip"),
                                      simulator=digest(HERE/"verify-wave4/review.py"))))
    print(metrics,flush=True)

if __name__=="__main__":main()
