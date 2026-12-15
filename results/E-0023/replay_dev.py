"""Reproduce the selected trained snapshot on dev with the predeclared primary stream."""
import argparse
import hashlib
import json
import re
import numpy as np

from run import RUNS, bank, environment, log, save, sha
from policy_impl import BlindView, HERE, MOVES, PRIMARY_SEED, load_policy
from maze.environment import Status


def main(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,63}",run_id):
        raise ValueError("A separate registered run ID is required")
    result=json.loads((HERE/"results.json").read_text())
    weights=HERE/result["weights"]
    if sha(weights)!=result["weights_sha256"] or result["primary_seed"]!=PRIMARY_SEED:
        raise ValueError("Freeze differs from selection")
    source=RUNS/result["selected"]/"episodes.jsonl"
    expected={r["name"]:r for v in source.read_text().splitlines() if (r:=json.loads(v))["seed"]==PRIMARY_SEED}
    cases=bank("dev")
    if set(expected)!={r["name"] for r in cases}:
        raise ValueError("Incomplete reference")
    out=RUNS/run_id
    out.mkdir(exist_ok=False)
    save(out/"inputs.json",dict(seed=PRIMARY_SEED,weights=sha(weights),reference=sha(source)))
    rows=[]
    for row in cases:
        # A new wrapper brings a fresh primary-seed PCG64 to every map.
        policy=load_policy(weights)
        env=environment(row)
        moves=[]
        digest=hashlib.sha256()
        while env.status is Status.RUNNING:
            view=BlindView.observe(env.view)
            p=policy.distribution.probabilities(view)
            digest.update(np.asarray(p,dtype="<f8").tobytes())
            command=policy(view)
            moves.append(str(MOVES.index(command)))
            env.step(command)
        actual=dict(name=row["name"],status=env.status.name,steps=env.steps,moves="".join(moves),
                    distributions_sha256=digest.hexdigest())
        actual["match"]=all(actual[k]==expected[row["name"]][k] for k in ("status","steps","moves","distributions_sha256"))
        log(out,"episodes.jsonl",actual)
        rows.append(actual)
    summary=dict(n=len(rows),matches=sum(r["match"] for r in rows),success=sum(r["status"]=="SUCCESS" for r in rows))
    save(out/"summary.json",summary)
    print(summary)
    if summary["matches"]!=len(rows):
        raise RuntimeError("Independent dev replay differs")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--registered-id",required=True)
    main(parser.parse_args().registered_id)
