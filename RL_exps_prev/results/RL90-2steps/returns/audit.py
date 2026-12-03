"""Replay stored branches and candidate trips directly with the project Environment."""
import argparse
from collections import Counter
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path("C:/Users/David/University/Diplom")
sys.path.insert(0,str(ROOT))
from maze.environment import Environment,Status
from maze.interface import Move
from maze.grid import destination
from maze.levels import Level

MOVES=tuple(Move)
def audit(source,bank):
    table={r["geometry"]:r for s in bank.read_bytes().splitlines() if (r:=json.loads(s))}
    counts=Counter()
    for line in source.read_bytes().splitlines():
        rec=json.loads(line)
        row=table[rec["geometry"]]
        assert row["name"]==rec["name"]
        level=Level.parse("\n".join((row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"])))
        env=Environment(level,health_period=2)
        pts={q["step"]:q for q in rec.get("branches",[])}
        for i,a in enumerate(rec["baseline"]["actions"]):
            if i in pts:
                q=pts[i]
                own=int(a)
                assert own==q["own"]
                legal={str(j) for j,m in enumerate(MOVES) if destination(env.view.window,(1,1),m)}
                assert legal==set(q["outcomes"])
                assert q["outcomes"][a][2]==rec["baseline"]["actions"][i:]
                for first,(status,_,actions) in q["outcomes"].items():
                    e=copy(env)
                    e._memory=copy(env._memory)
                    assert actions[0]==first
                    for act in actions:
                        e.step(MOVES[int(act)])
                    assert e.status.name==status
                    counts["counterfactual_actions"]+=len(actions)
                    counts["counterfactual_continuations"]+=1
            env.step(MOVES[int(a)])
        baseline=rec["baseline"]
        assert (env.status.name,env.refuels,env.repairs,env.fuel,env.health,env.steps)==tuple(
            baseline[k] for k in ("status","refuels","repairs","fuel","health","steps"))
        counts["maps"]+=1
        counts["baseline_actions"]+=env.steps
        for trip in rec.get("trips",{}).values():
            env.reset()
            for a in trip["actions"]:
                env.step(MOVES[int(a)])
            assert (env.status.name,env.refuels,env.repairs,env.fuel,env.health,env.steps)==tuple(
                trip[k] for k in ("status","refuels","repairs","fuel","health","steps"))
            counts["policy_actions"]+=env.steps
            counts["policy_trips"]+=1
    record=dict(source=source.name,sha256=sha256(source.read_bytes()).hexdigest(),counts=dict(counts),
                bank_sha256=sha256(bank.read_bytes()).hexdigest(),physics_sha256=sha256((ROOT/"maze/environment.py").read_bytes()).hexdigest())
    source.with_suffix(".audit.json").write_text(json.dumps(record,indent=2))
    return record
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=["train","dev","fresh","fresh-next","fresh-final"])
    ap.add_argument("files",nargs="+")
    args=ap.parse_args()
    bank=HERE/(args.split+"-train.jsonl") if args.split.startswith("fresh") else ROOT/("results/E-0016/data/"+args.split+".jsonl")
    for filename in args.files:
        print(audit(HERE/filename,bank),flush=True)
