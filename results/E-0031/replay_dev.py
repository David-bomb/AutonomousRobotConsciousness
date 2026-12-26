"""Independent full dev replay through the public load_policy entry point."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import RUNS, bank, env_for, getview, lines, log, read, save, sha, Status
from policy_impl import MOVES, load_policy


def main(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,63}",run_id):
        raise ValueError("Provide a registered verifier ID")
    weights=RUNS/"PO02/final.pt"
    expected=RUNS/"PO03/episodes.jsonl"
    if sha(weights)!=read(RUNS/"PO03/manifest.json")["weights"]:
        raise ValueError("Frozen weights differ")
    if sha(expected)!=read(RUNS/"PO03/summary.json")["artifacts"]["episodes.jsonl"]:
        raise ValueError("PO03 reference differs")
    out=RUNS/run_id
    data=bank("dev")
    ref={r["name"]:r for r in lines(expected)}
    if len(ref)!=100 or set(ref)!=set(data):
        raise ValueError("Dev references are incomplete")
    out.mkdir(exist_ok=False)
    save(out/"inputs.json",dict(weights=sha(weights),reference=sha(expected)))
    exact=success=0
    for name,row in data.items():
        env,actor=env_for(row),load_policy(weights)
        seq=[]
        while env.status is Status.RUNNING:
            action=actor(getview(env))
            seq.append(str(MOVES.index(action)))
            env.step(action)
        record=dict(name=name,moves="".join(seq),status=env.status.name,steps=env.steps)
        record["exact"]=all(record[k]==ref[name][k] for k in ("moves","status","steps"))
        exact+=record["exact"]
        success+=env.status is Status.SUCCESS
        log(out/"episodes.jsonl",record)
    save(out/"summary.json",dict(maps=len(data),exact=exact,success=success))
    if exact!=100:
        raise RuntimeError("Independent dev replay differs")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--registered-id",required=True)
    main(parser.parse_args().registered_id)
