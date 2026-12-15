"""Replay all selection arms and count terminal successes independently by geometry."""
import argparse
from collections import Counter
import json
from audit_fuel_gradient import Board,Trip
from pack_selection_runs import pack,confirmed_credit
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put


def main(family):
    folder=HERE/"terminal-confirmation"/family;selection=json.loads((folder/"selection.json").read_bytes())
    winner=selection["winner"];cfg=selection["selection"];metrics={}
    confirmed=confirmed_credit(folder) if family=="combined-credit" and winner is not None else None
    train=list(map(json.loads,(ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines()))
    stages=[]
    for offset,name,n,ids in ((0,"fit",80,range(13)),(100,"pick",100,map(int,cfg))):
        rows=[train[offset+t*25+j] for j in range(25) for t in range(4)][:n]
        stages.append((name,rows,list(ids),SURVEY/"action-search"/family/name))
    if winner is not None:
        decision=json.loads((folder/"decision.json").read_bytes())
        for i in (1,2):
            path=HERE/(family+"-hold")/f"block-{i}.jsonl"
            stages.append((f"hold{i}",list(map(json.loads,path.read_bytes().splitlines())),[0,winner],folder))
    for stage,rows,ids,logs in stages:
        facts=Counter();wins=Counter();changes=Counter()
        for row in rows:
            b=Board(row);paths={};outcomes={}
            for i in ids:
                r=(confirmed[row["name"]][i] if confirmed is not None and stage.startswith("hold")
                   else json.loads((logs/f"{row['name']}.{i}.json").read_bytes()))
                assert (r["id"],r["geometry"],r["config"])==(row["name"],row["geometry"],i)
                paths.setdefault(r["actions"],[]).append(r)
            for action,group in paths.items():
                trip=Trip(b);moves=bytes.fromhex(action)
                for a in moves:trip.step(a)
                verdict=trip.verdict();facts["independent_actions"]+=len(moves)
                for r in group:
                    assert all(r[key]==verdict[key] for key in ("outcome","steps","refuels","repairs"))
                    success=trip.status=="SUCCESS";wins[r["config"]]+=success;outcomes[r["config"]]=success
                    facts.update(episodes=1,logged_actions=len(moves))
            if stage.startswith("hold"):
                changes.update(gain=int(outcomes[winner] and not outcomes[0]),loss=int(outcomes[0] and not outcomes[winner]))
        if stage in ("fit","pick"):
            for k,v in cfg.items():assert wins[int(k)]==v[int(stage=="pick")]
        else:
            v=decision["blocks"][int(stage[-1])-1]
            assert (v["baseline"],v["candidate"],v["rescued"],v["lost"])==(wins[0],wins[winner],changes["gain"],changes["loss"])
        metrics[stage]=dict(facts=facts,wins=wins,changes=changes,geometries=len(rows))
    pack(family)
    put(folder/"independent-replay.json",encode(dict(stages=metrics,selection=digest(folder/"selection.json"),
        archive=digest(HERE/(family+"-selection-trips.zip")),simulator=digest(HERE/"verify-wave4/review.py"))))
    print(family,[(k,v["facts"]["independent_actions"]) for k,v in metrics.items()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family");main(p.parse_args().family)
