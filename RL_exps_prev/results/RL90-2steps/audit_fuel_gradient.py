"""Replay the train-only next-F-reading interventions and their physical controls."""
from collections import Counter,deque
import json
import sys
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
from pack_selection_runs import archive
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def goal_dist(b):
    dist={b.goal:0};queue=deque(dist)
    while queue:
        p=queue.popleft()
        for q in b.table[p]:
            if q not in dist:dist[q]=dist[p]+1;queue.append(q)
    return dist


def main():
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    source=SURVEY/"fuel-gradient-trips";arms=[Counter() for _ in range(7)]
    by_tier={};replayed=0;files=[];options=None
    for i in range(600):
        name=f"{i:05}.json";p=source/name;files.append(p)
        r=json.loads(p.read_bytes());row=json.loads(raw[i]);b=Board(row);goal=goal_dist(b)
        assert row["geometry"]==r["geometry"]
        if options is None:options=list(r["options"])
        assert r["options"]==options
        original=json.loads((SURVEY/"late-opportunity-data"/name).read_bytes())["base"]
        before=original["outcome"]=="SUCCESS"
        assert all(r["arms"]["0"][k]==original[k] for k in ("actions","outcome"))
        groups={}
        for k in range(7):
            data=r["arms"][str(k)]
            groups.setdefault(data["actions"],[]).append((k,data))
        for log,rows in groups.items():
            trip=Trip(b);moves=bytes.fromhex(log);replayed+=len(moves)
            changed={}
            for k,data in rows:
                for j,own,a in data["changes"]:changed.setdefault(j,[]).append((k,own,a))
            for j,a in enumerate(moves):
                for k,own,actual in changed.get(j,[]):
                    assert actual==a and a!=own
                    dist=b.lengths["F"];u=trip.p
                    assert dist[b.table[u][a]]==dist[u]-1 and dist[b.table[u][own]]>=dist[u]
                    margin,strict=options[k-1]
                    assert 0<=trip.f-dist[u]<=margin and (not strict or goal[u]>trip.f)
                trip.step(a)
            for k,data in rows:
                assert trip.status==data["outcome"] and trip.services["R"]==data["repairs"] and trip.services["F"]==data["refuels"]
                n=len(data["changes"]);after=trip.status=="SUCCESS"
                facts=dict(success=int(after),gain=int(after and not before),loss=int(before and not after),
                           edits=n,changed=int(bool(n)),actions=len(moves))
                arms[k].update(facts)
                by_tier.setdefault(row["tier"],[Counter() for _ in arms])[k].update(facts)
    archive("fuel-gradient-oracle-trips",files)
    put(SURVEY/"fuel-gradient-audit.json",encode(dict(maps=600,options=options,arms=arms,by_tier=by_tier,
        independently_replayed_actions=replayed,archive=digest(HERE/"fuel-gradient-oracle-trips.zip"),
        independent=digest(HERE/"verify-wave4/review.py"))))
    print(len(files),replayed,[dict(a) for a in arms],flush=True)


if __name__=="__main__":main()
