"""Replay every specialist, and verify that the routing input remains observable from A to B."""
from collections import Counter
import json
import sys
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
from pack_selection_runs import archive
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def independent_features(b):
    xy=lambda p:(p%b.width,p//b.width)
    f,r=([xy(p) for p in b.points[k]] for k in "FR");goal=xy(b.goal)
    result=sorted((b.width,b.height))
    for pairs in ([f],[r],[(a,c) for a in f for c in r],[(a,goal) for a in f],[(a,goal) for a in r]):
        diffs=[(abs(a[0]-c[0]),abs(a[1]-c[1])) for a,c in pairs]
        for func in (max,sum):result.extend(sorted(func(d)//3 for d in diffs))
    def edge(pt):return min(pt[0],pt[1],b.width-1-pt[0],b.height-1-pt[1])//3
    return result+sorted(map(edge,f))+sorted(map(edge,r))+[edge(goal)]


def main():
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    folder=SURVEY/"router-trips";files=[];totals=Counter();cohorts={}
    for i,line in enumerate(raw[:1600]):
        row=json.loads(line);b=Board(row);path=folder/f"{i:05}.json";files.append(path)
        r=json.loads(path.read_bytes());assert r["features"]==independent_features(b) and row["geometry"]==r["geometry"]
        repeats={}
        for k in range(6):
            path=folder/(row["name"]+f".{k}.json");files.append(path);s=json.loads(path.read_bytes())
            assert r["arms"][k]==s["outcome"] and row["geometry"]==s["geometry"]
            log=s["actions"]
            if log not in repeats:
                trip=Trip(b)
                for a in bytes.fromhex(log):
                    trip.snapshot()
                    for kind in "FR":
                        mark=ord(kind)
                        assert trip.memory.count(mark)==2 and all(trip.memory[p]==mark for p in b.points[kind])
                    trip.step(a)
                repeats[log]=trip;totals["distinct_replayed_actions"]+=trip.n
            trip=repeats[log]
            assert trip.status==s["outcome"] and trip.n==s["steps"]
            assert s["refuels"]==trip.services["F"] and s["repairs"]==trip.services["R"]
            totals["all_actions"]+=trip.n
        y=[v=="SUCCESS" for v in r["arms"]]
        for name in ("all",row["tier"],row["family"]):
            group=cohorts.setdefault(name,Counter())
            group["maps"]+=1;group["oracle"]+=any(y);group["disagree"]+=len(set(y))>1
            for k,won in enumerate(y):group[str(k)]+=won
    archive("landmark-router-training-trips",files)
    put(SURVEY/"router-audit.json",encode(dict(counts=totals,cohorts=cohorts,
        archive=digest(HERE/"landmark-router-training-trips.zip"),physics=digest(HERE/"verify-wave4/review.py"))))
    print(totals,cohorts["all"],flush=True)


if __name__=="__main__":main()
