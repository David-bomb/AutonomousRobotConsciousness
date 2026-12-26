"""Локализовать первое расхождение двух ветвей, пока обе предъявляют только ближние цели."""
from pathlib import Path
import json

import torch
from protocol import HERE, course, digest, read

OUT = HERE / "distance-pair-repro"
BRANCH = "grpo-g4-achieved34-distances-s95002-long-achieved-"
ARMS = ("near", "adaptive")
BUDGETS = (16384, 65536, 131072)


def main():
    torch.set_num_threads(1)
    roots = [HERE / "runs" / (BRANCH+a) for a in ARMS]
    spec = dict(driver=digest(Path(__file__)), plans=digest(HERE/"long-achieved/training-registration.json"),
                files={a: {str(b): digest(p/str(b)/"summary.json") for b in BUDGETS} for a,p in zip(ARMS,roots,strict=True)},
                design="Same-seed warm near and adaptive curricula had zero far draws in the first three budget blocks. "
                "Check exact parameter tensors, first optimizer statistic, first different physical command and first different "
                "task by original group index. Compute paired native dev outcomes and verify actual far task exposure. "
                "Only sealed training tape prefixes and saved evaluations are used.")
    course.register(OUT/"registration.json", spec)
    tables = []
    for root in roots:
        end = read(root/str(BUDGETS[-1])/"summary.json")["groups"]
        with (root/"groups.jsonl").open(encoding="utf-8") as f:
            table = [json.loads(next(f)) for _ in range(end)]
        assert all(g["group"] == i+1 and g["kind"] != "far" for i,g in enumerate(table))
        tables.append(table)
    first = {}
    for a,b in zip(*tables):
        i = a["group"]
        for field in ("task", "kind", "mean_loss", "max_grad", "updates", "commands"):
            if field not in first and a[field] != b[field]:
                first[field] = dict(group=i, near=a[field], adaptive=b[field])
        if "ride" not in first:
            for j,(left,right) in enumerate(zip(a["rides"],b["rides"],strict=True)):
                if left["commands"] != right["commands"]:
                    s,t = left["commands"],right["commands"]
                    k = next((k for k,(x,y) in enumerate(zip(s,t)) if x!=y),min(len(s),len(t)))
                    first["ride"] = dict(group=i, ride=j, step=k+1, same_task=a["task"]==b["task"],
                                         prefix=s[:k], near=s[k:k+1], adaptive=t[k:k+1])
                    break
    results = {}
    for budget in BUDGETS:
        dirs = [root/str(budget) for root in roots]
        summaries = [read(p/"summary.json") for p in dirs]
        configs = [{k:v for k,v in s["config"].items() if k != "course"} for s in summaries]
        assert configs[0] == configs[1] and configs[0]["far_per_six"] == 0
        states = [torch.load(p/"weights.pt",map_location="cpu",weights_only=True)["state"] for p in dirs]
        diffs = [(states[0][k].double()-states[1][k].double()).abs() for k in states[0]]
        winners = [{r["name"] for r in read(p/"dev/rides.json") if r["success"]} for p in dirs]
        results[str(budget)] = dict(groups=[s["groups"] for s in summaries], identical_scalars=sum(int((d==0).sum()) for d in diffs),
            scalars=sum(d.numel() for d in diffs), max_abs=max(float(d.max()) for d in diffs),
            dev=[s["dev"] for s in summaries],shared=len(set.intersection(*winners)),
            near_only=len(winners[0]-winners[1]),adaptive_only=len(winners[1]-winners[0]))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),first=first,points=results))
    print("Paired near courses",first,results,flush=True)


if __name__ == "__main__":
    main()
