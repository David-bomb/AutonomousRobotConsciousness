"""Reproduce the predetermined final MX03 on E-0018 dev under a new registered ID."""
import argparse
import re
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import RUNS,bank,environment,log,save
from policy_impl import BlindView,HERE,MOVES,load_policy,sha
from analyze import lines,read
from maze.environment import Status


def main(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,63}",run_id):
        raise ValueError("Provide a newly registered verifier run ID")
    meta=read(RUNS/"MX03/manifest.json")
    weights=RUNS/"MX02T/step-12.pt"
    if sha(weights)!=meta["source_sha256"]:
        raise ValueError("Selected weights differ")
    ref=RUNS/"MX03/episodes.jsonl"
    reference={r["name"]:r for r in lines(ref)}
    data=bank("dev")
    if len(reference)!=100 or set(reference)!={r["name"] for r in data}:
        raise ValueError("Reference panel incomplete")
    out=RUNS/run_id
    out.mkdir(exist_ok=False)
    save(out/"inputs.json",dict(id=run_id,reference=sha(ref),weights=sha(weights),dev=meta["hash"]))
    exact=success=0
    for r in data:
        env,actor=environment(r),load_policy(weights)
        actions=[]
        while env.status is Status.RUNNING:
            action=actor(BlindView.observe(env.view))
            actions.append(str(MOVES.index(action)))
            env.step(action)
        obs=dict(name=r["name"],status=env.status.name,steps=env.steps,moves="".join(actions))
        obs["match"]=all(obs[k]==reference[r["name"]][k] for k in ("status","steps","moves"))
        exact+=obs["match"]
        success+=env.status is Status.SUCCESS
        log(out,"episodes.jsonl",obs)
    save(out/"summary.json",dict(n=len(data),exact=exact,success=success))
    print(exact,success)
    if exact!=100:
        raise RuntimeError("Independent dev replay differs")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--registered-id",required=True)
    main(parser.parse_args().registered_id)
