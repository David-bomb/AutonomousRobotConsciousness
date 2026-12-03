"""Reconstruct registered E52 contrasts from completed primary dev and diagnostic data."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

EV = Path(__file__).resolve().parent
RUN = EV.parent/"runs"


def primary(path):
    rows = [json.loads(s) for s in path.read_bytes().splitlines()]
    result = {r["name"]:r for r in rows}
    assert len(result)==len(rows)
    return result


def metrics(stage, tag, split):
    folder = RUN/stage
    names = json.loads((RUN/"D00/split.json").read_bytes())["audit"]
    path = folder / (tag+"-dev.jsonl" if split=="dev" else tag+"-audit/rollouts.jsonl")
    data = primary(path)
    assert len(data)==(100 if split=="dev" else 40)
    if split=="diagnostic":
        assert set(data)==set(names)
    for r in data.values():
        assert r["success"]==(r["status"]=="SUCCESS") and r["steps"]==len(r["moves"])
        if split=="diagnostic":
            src=path.parent/r["name"]/"oracle-trace.npz"
            assert sha256(src.read_bytes()).hexdigest()==r["trace_sha"]
            with np.load(src,allow_pickle=False) as z:
                s=z["states"]
                moves=np.array(list(r["moves"]),dtype=int)
                assert np.array_equal(s[:,4],moves) and s.shape==(len(moves),15)
                length=s[:,7:]
                chosen=length[np.arange(len(s)),moves]
                fatal=np.flatnonzero((length>0).any(1)&(chosen<0))
                stop=int(fatal[0]) if len(fatal) else None
                assert stop==r["fatal"] and (stop is not None and stop<20)==r["early_fatal"]
    return data


def compare(mode):
    configs = {"initial":("D00","initial"),"dagger":("D03","student"),
               "witness":("D03","witness"),"ppo":("D05","rl")}
    pairs = [("initial","dagger"),("witness","dagger"),("dagger","ppo"),("initial","ppo")]
    if mode=="long":
        configs.update(long=("DXL-E","student"),long_witness=("DXL-E","witness"),small=("DXL-E","small"))
        pairs += [("ppo","long"),("small","long"),("long_witness","long")]
    results = {}
    for split in ("dev","diagnostic"):
        groups={k:metrics(*v,split) for k,v in configs.items()}
        if split=="dev":
            ref=primary(RUN.parents[1]/"E-0047/runs/J03/mix.jsonl")
            for name,r in groups["initial"].items():
                assert all(r[k]==ref[name][k] for k in ("moves","status","steps","repairs","refuels"))
        for field in (("success",) if split=="dev" else ("success","early_fatal")):
            comp = {}
            for a,b in pairs:
                x,y=groups[a],groups[b]
                assert set(x)==set(y)
                wins=sum(bool(y[n][field]) and not x[n][field] for n in x)
                lost=sum(bool(x[n][field]) and not y[n][field] for n in x)
                comp[a+"-to-"+b]=dict(before=sum(r[field] for r in x.values()),after=sum(r[field] for r in y.values()),
                                       gained=wins,lost=lost,delta=wins-lost)
            results[split+"-"+field]=comp
    with (EV/("contrast-"+mode+".json")).open("x",encoding="utf-8") as file:
        json.dump(results,file,indent=2)
        file.write("\n")
    print(results["dev-success"])


if __name__=="__main__":
    compare(sys.argv[1])
