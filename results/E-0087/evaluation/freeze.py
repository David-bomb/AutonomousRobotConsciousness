"""Bind the preregistered final E87 RL snapshot and all public model dependencies."""
import json
from repeat import EXP, HERE, ROOT, DEV, DEV_HASH, OUT, rows, sha, put


def main():
    job=EXP/"runs"
    handoff=json.loads((EXP/"handoff.json").read_bytes())
    weights,reference=EXP/handoff["weights"],EXP/handoff["reference"]
    assert weights==job/"F87-RT/final.pt" and reference==job/"F87-E/RL.jsonl"
    digest=sha(weights)
    assert handoff["scope"]=="E18-dev only" and handoff["dev_sha"]==DEV_HASH==sha(DEV)
    assert digest==handoff["sha"]==json.loads((job/"F87-RT/result.json").read_bytes())["sha"]
    assert sha(reference)==handoff["reference_sha"]
    assert digest==json.loads((job/"F87-E/weights.json").read_bytes())["RL"]
    assert len(rows(reference))==len({r["name"] for r in rows(reference)})==100
    src=EXP/"policy_impl.py"
    assert sha(src)==handoff["code"]==json.loads((job/"F87-E/inputs.json").read_bytes())["code"]["policy_impl.py"]
    external=ROOT/"results/E-0078"
    rank=ROOT/"results/E-0041/runs/Y05/frozen.pt"
    assert sha(rank)=="a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a"
    files=[src,weights,reference,DEV,rank,ROOT/"results/E-0018/policy.py",
           *(external/name for name in ("service_expert.py","guard_base.py","direction_base.py","route_base.py")),
           *(ROOT/"maze"/name for name in ("environment.py","grid.py","interface.py","memory.py","levels.py")),
           HERE/"repeat.py",HERE/"freeze.py"]
    OUT.mkdir(exist_ok=False)
    put(OUT/"freeze.json", dict(weights=str(weights.relative_to(ROOT)),trace=str(reference.relative_to(ROOT)),
          hashes={str(p.relative_to(ROOT)):sha(p) for p in files},source_handoff_sha=sha(EXP/"handoff.json"),
          selection="last registered F87-RT independent of E18-dev score",dataset="E18-dev, 100 official initial states"))


if __name__=="__main__":
    main()
