"""Locate provably failed backtracks on held training traces before assessing a controller change."""
import json
import sys
from collections import Counter
import numpy as np
from policy import HERE,ROOT,MOVES
sys.path.insert(0,str(HERE.parent/"fuelreturn"))
from runtime import env_for,Status
from known_return import fatal,reverse
from range_shield import veto
from maze.grid import destination


def main():
    bank={r["geometry"]:r for r in map(json.loads,(ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines())}
    files=[p for s in ("fit","pick") for p in sorted((HERE/"action-search/composed"/s).glob("*.7.json"))]
    counts=Counter()
    opportunities=[]
    for p in files:
        receipt=json.loads(p.read_bytes())
        env=env_for(bank[receipt["geometry"]])
        pair=None,None
        first=None
        for a in bytes.fromhex(receipt["actions"]):
            v=env.view
            if reverse(v,a) and min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)<=10:
                counts["observed_returns"]+=1
                if not veto(v,pair,a) and fatal(v,pair,a):
                    counts["new_certificates"]+=1
                    alternative=[b for b,m in enumerate(MOVES) if b!=a and destination(v.window,(1,1),m) is not None
                                 and not fatal(v,pair,b)]
                    if alternative and first is None:
                        first=dict(name=receipt["id"],geometry=receipt["geometry"],step=env.steps,old=a,
                                   alternatives=alternative,outcome=receipt["outcome"])
                        assert first["outcome"]!="SUCCESS",first
            pair=v.fuel_distance,v.repair_distance
            env.step(MOVES[a])
        assert env.status.name==receipt["outcome"]
        counts["maps"]+=1
        if first:opportunities.append(first)
        if counts["maps"]%30==0:print(dict(counts),len(opportunities),flush=True)
    dst=HERE/"known-return-profile.json"
    dst.write_text(json.dumps(dict(counts=dict(counts),opportunities=opportunities),indent=2))


if __name__=="__main__":main()
