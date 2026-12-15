"""Profile the earliest feasible correction and check every exclusion against a train-only full-map teacher."""
from collections import Counter
from importlib import import_module
from hashlib import sha256
import json
import sys
import numpy as np

from range_shield import admissible
from policy import HERE, ROOT, MOVES
from maze.grid import destination

sys.path.insert(0,str(HERE.parent/"fuelreturn"))
from runtime import env_for, Status
from fuel_policy import coverage


def main():
    bank={r["geometry"]:r for r in map(json.loads,(ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines())}
    paths=[p for split in ("fit","pick") for p in sorted((HERE/"action-search/composed"/split).glob("*.7.json"))]
    tutor=import_module("results.RL-2steps.shared.teacher")
    stats=Counter()
    possible_replacements=[]
    for path in paths:
        receipt=json.loads(path.read_bytes())
        row=bank[receipt["geometry"]]
        env=env_for(row)
        teacher=tutor.Teacher(env.level)
        pair=(None,None)
        first=None
        for a in bytes.fromhex(receipt["actions"]):
            assert env.status==Status.RUNNING
            v=env.view
            if min(coverage(v.memory))>=9:
                # Both full service windows are observable; the policy keeps the existing late phase here.
                break
            if min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)<=8:
                mask=sum(1<<i for i,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None)
                if mask.bit_count()>1:
                    possible,nodes,contradictions=admissible(v,pair,mask,3)
                    original=admissible(v,pair,mask,0)[0]
                    assert possible&~original==0
                    truth=teacher.scores(env)<tutor.INF
                    actual=sum(1<<int(i) for i in np.flatnonzero(truth))
                    assert not actual&~possible,(row["name"],env.steps,possible,actual)
                    stats.update(states=1,eligible_actions=mask.bit_count(),true_viable=actual.bit_count(),
                                 rejected=(mask&~possible).bit_count(),incremental=(original&~possible).bit_count(),
                                 nodes=nodes,contradictions=contradictions)
                    if possible and not possible&(1<<a) and first is None:
                        first=dict(id=row["name"],step=env.steps,prior=receipt["outcome"],old=a,possible=possible,
                                   refinement=bool(original&(1<<a)),truth=actual)
            pair=v.fuel_distance,v.repair_distance
            env.step(MOVES[a])
        if first:
            assert first["prior"]!="SUCCESS",first
            possible_replacements.append(first)
        stats["maps"]+=1
        if stats["maps"]%30==0:print(dict(stats),len(possible_replacements),flush=True)
    out=dict(stats=dict(stats),opportunities=possible_replacements,
        source=sha256((HERE/"range_proof.cpp").read_bytes()).hexdigest(),
        native=sha256((HERE/"range_proof.dll").read_bytes()).hexdigest())
    (HERE/"range-proof-audit.json").write_text(json.dumps(out,indent=2))
    print(out["stats"],len(possible_replacements),flush=True)


if __name__=="__main__":main()
