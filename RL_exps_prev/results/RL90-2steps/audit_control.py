"""Replay every sealed action with a separate grid, sensor and resource implementation."""
import argparse
from collections import Counter
import json
import sys

from prepare_wave3 import HERE, DIP, digest, encode, put

sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board, trace, sha, load_banks


def run(wave, parent, pre, seal_hash):
    seal=DIP/f"wave{wave}"/"seal.json"
    assert digest(seal)==seal_hash
    spec=json.loads(seal.read_bytes())
    assert all(digest((seal.parent/n).resolve())==h for n,h in spec["files"].items())
    banks,_=load_banks([((seal.parent/n).resolve(),h) for n,h in spec["extra_train"].items()])
    parent_rows=json.loads((DIP/f"wave{parent}-control"/"episodes.json").read_bytes())
    old={(r["split"],r["geometry"]):r for r in parent_rows}
    dev={r["geometry"]:sha(bytes.fromhex(r["actions"])) for r in map(json.loads,pre.read_bytes().splitlines())}
    folder=DIP/f"wave{wave}-control"
    results=[]
    pairs={}
    counts={}
    for split,rows in banks.items():
        delta=Counter()
        outcomes=Counter()
        for row in rows:
            data=trace(Board(row),folder,split,seal_hash)
            prev=old[split,row["geometry"]]
            a=prev["final"]["outcome"]=="SUCCESS"
            b=data["final"]["outcome"]=="SUCCESS"
            delta["gained"]+=b and not a
            delta["lost"]+=a and not b
            delta["unchanged_actions"]+=prev["actions_sha256"]==data["actions_sha256"]
            delta["steps"]+=data["final"]["steps"]
            outcomes[data["final"]["outcome"]]+=1
            if split=="dev":assert dev[data["geometry"]]==data["actions_sha256"]
            results.append(data)
        pairs[split]=dict(delta)
        counts[split]=dict(outcomes)
        print(split,pairs[split],counts[split],flush=True)
    assert results==json.loads((folder/"episodes.json").read_bytes())
    summary=json.loads((folder/"summary.json").read_bytes())
    assert all(summary["banks"][s]["outcomes"]==v for s,v in counts.items())
    receipt=dict(seal=seal_hash,parent=parent,paired=pairs,outcomes=counts,dev_exact_actions=len(dev),
                 moves=sum(x["steps"] for x in pairs.values()),summary=digest(folder/"summary.json"),
                 episodes=digest(folder/"episodes.json"),checker=digest(HERE/"verify-wave4/review.py"))
    out=HERE/f"wave{wave}-control"
    out.mkdir(exist_ok=True)
    for name in ("conditions.json","summary.json","episodes.json"):
        put(out/name,(folder/name).read_bytes())
    put(out/"independent-replay.json",encode(receipt))


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("wave",type=int)
    p.add_argument("parent",type=int)
    p.add_argument("pre",type=Path)
    p.add_argument("seal")
    a=p.parse_args()
    run(a.wave,a.parent,a.pre,a.seal)
