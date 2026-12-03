"""Pin frozen weights, imports, raw development trajectories and training evidence for F."""

import json
from pathlib import Path
import platform

from base86 import DEV, HERE, RESULTS, ROOT, RUNS, PINS, sha, save


def main():
    directory = RUNS/"CW05-F"
    directory.mkdir(exist_ok=False)
    score = json.loads((RUNS/"CW04/result.json").read_bytes())
    frozen = RUNS/"CW04/frozen.pt"
    if sha(frozen) != score["frozen_sha256"] or sha(frozen) != sha(RUNS/"CW03/both.pt"):
        raise ValueError("the delivered policy must be the final trained both-sensor arm")
    inputs = {f"results/E-0086/{n}":sha(HERE/n) for n in ("actor86.py","world86.py","cert86.py")}
    for rel in ("E-0018/policy.py","E-0078/route_base.py"):
        inputs["results/"+rel] = sha(RESULTS/rel)
    inputs["results/E-0086/runs/CW04/frozen.pt"] = sha(frozen)
    training = {}
    for mode in ("both","none"):
        records = []
        for tag in ("CW03p","CW03"):
            records.extend(json.loads(s) for s in (RUNS/tag/f"updates-{mode}.jsonl").read_bytes().splitlines())
        training[mode] = {
            "updates":len(records), "episodes":sum(len(r["rewards"]) for r in records),
            "native_rewards_1":sum(sum(r["rewards"]) for r in records),
            "positive_gradient_steps":sum(r["gradient_norm"]>0 for r in records),
            "changed_parameter_steps":sum(r["max_weight_change"]>0 for r in records),
            "positive_probability_steps":sum(r["max_probability_change"]>0 for r in records),
            "same_input_decisions":sum(r["n_shared"] for r in records),
            "argmax_changes_within_step":sum(r["changed_argmax_this_step"] for r in records),
            "argmax_changes_vs_start":sum(r["changed_argmax_since_start"] for r in records),
            "device":sorted({r["device"] for r in records}),
            "max_memory_reserved":max(r["memory_reserved"] for r in records),
            "last_weights_sha256":sha(RUNS/"CW03"/f"{mode}.pt"),
        }
    logs = {}
    for tag in ("CW03p","CW03","CW04"):
        for p in (RUNS/tag).iterdir():
            if p.is_file():
                logs[p.relative_to(HERE).as_posix()] = sha(p)
    replay = RESULTS/"E-0086/evaluation/replay_pinned.py"
    manifest = {"experiment":"E-0086","run":"F86-DEV","module":"actor86.py",
                "weights":"runs/CW04/frozen.pt","reference":"runs/CW04/both-rl.jsonl",
                "reference_sha256":sha(RUNS/"CW04/both-rl.jsonl"),
                "runner_sha256":sha(replay),"runtime":inputs,"python":platform.python_version(),
                "dev_sha256":PINS[DEV],"all_runs":logs,
                "physics":{f"maze/{n}.py":sha(ROOT/"maze"/(n+".py")) for n in ("environment","levels","interface","memory","grid")}}
    save(directory/"handoff.json",manifest)
    save(directory/"training-evidence.json",training)


if __name__ == "__main__":
    main()
