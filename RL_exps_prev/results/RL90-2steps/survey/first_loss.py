"""Locate the first irreversible action on terminal failures from a training split."""
import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from policy import HERE,ROOT,MOVES
from maze.environment import Environment,Status
from maze.levels import Level

teacher=import_module("results.RL-2steps.shared.teacher")

def analyze(row,trip):
    level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    env=Environment(level,health_period=2);oracle=teacher.Teacher(level)
    pair=(None,None);trail=[];visits=Counter()
    for step,action in enumerate(bytes.fromhex(trip["actions"])):
        v=env.view
        visits[v.position]+=1
        q=oracle.scores(env)
        if q[action]>=teacher.INF:
            good=[i for i,z in enumerate(q) if z<teacher.INF]
            if not good:raise ValueError(("unviable before selected action",row["name"],step))
            grad=oracle.gradients(env)
            return dict(id=row["name"],geometry=row["geometry"],tier=row["tier"],family=row["family"],
                        step=step,position=v.position,visits=visits[v.position],outcome=trip["outcome"],
                        late=trip["activated"] is not None and step>=trip["activated"],action=action,
                        good=good,old=pair,sensors=[v.fuel_distance,v.repair_distance],
                        stock=[v.fuel,v.health],refuels=env.refuels,repairs=env.repairs,
                        chosen_delta=(grad[action]-1).tolist(),good_deltas=(grad[good]-1).tolist(),
                        tail=trail[-10:],window=v.window)
        trail.append([action,v.fuel_distance,v.repair_distance])
        pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[action])
    raise ValueError(("terminal failure lacks an irreversible action",row["name"]))

def main():
    p=argparse.ArgumentParser();p.add_argument("version");p.add_argument("split",choices=["fit","pick"])
    p.add_argument("config",type=int);a=p.parse_args()
    rows={r["name"]:r for r in map(json.loads,(ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines())}
    folder=HERE/"action-search"/a.version/a.split
    trips=[json.loads(f.read_bytes()) for f in sorted(folder.glob(f"*.{a.config}.json"))]
    assert trips and all(t["id"] in rows for t in trips)
    losses=[analyze(rows[t["id"]],t) for t in trips if t["outcome"]!="SUCCESS"]
    dst=HERE/f"loss-{a.version}-{a.split}-{a.config}.json"
    dst.write_text(json.dumps(dict(trips=len(trips),losses=losses),indent=2),encoding="utf8")
    print("trips",len(trips),"losses",len(losses))
    for item in losses:
        print(*(item[k] for k in ["tier","family","step","late","visits","stock","sensors","chosen_delta","good_deltas"]),flush=True)

if __name__=="__main__":main()
