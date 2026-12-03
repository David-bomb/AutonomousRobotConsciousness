"""Paired black-box policy search with physical terminal rewards on disjoint training maps."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
from policy import Controller, HERE, ROOT, MOVES
from maze.environment import Environment, Status
from maze.levels import Level


def configs():
    common = [0.6, 0.25, 1.7, 1.5, 2.5, 0.08]
    return [
        dict(route=common, gate=0, health_scale=1),
        dict(route=common, gate=1, health_scale=1.5),
        dict(route=[.15, .4, 2., 2.4, 4., .18], gate=1, health_scale=2),
        dict(route=[1.8, .25, 1.35, 3.2, 6., .12], gate=1, health_scale=1.85),
        dict(route=[.45, .15, 1.6, 1.6, 3., .18], gate=1, health_scale=1),
    ]


def drive(job):
    row, config_ids = job
    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    results = []
    for i in config_ids:
        model = Controller(configs()[i])
        env = Environment(level, health_period=2)
        actions = bytearray()
        while env.status == Status.RUNNING:
            a = int(model.scores(env.view).argmax())
            actions.append(a)
            env.step(MOVES[a])
        results.append(dict(config=i, geometry=row["geometry"], tier=row["tier"], id=row["name"],
                            outcome=env.status.name, steps=env.steps, fuel=env.refuels, repair=env.repairs,
                            actions=actions.hex()))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["fit","pick","dev"])
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--configs", default="0,1,2,3,4")
    p.add_argument("--workers", type=int, default=5)
    opts = p.parse_args()
    source = ROOT / ("results/E-0016/data/dev.jsonl" if opts.split == "dev" else "results/E-0016/data/train.jsonl")
    rows = [json.loads(line) for line in source.read_bytes().splitlines()]
    if opts.split != "dev":
        # Interleave the four difficulty tiers. The first two blocks have distinct training seeds.
        start = {"fit":0, "pick":100}[opts.split]
        rows = [rows[start+25*t+j] for j in range(25) for t in range(4)]
    configs_used = list(map(int, opts.configs.split(",")))
    folder = HERE / "rollouts" / opts.split
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(r, [k for k in configs_used if not (folder / f'{r["name"]}.{k}.json').exists()])
            for r in rows[:opts.count]]
    with ProcessPoolExecutor(opts.workers) as pool:
        for n, group in enumerate(pool.map(drive, (j for j in jobs if j[1])),1):
            for r in group:
                path = folder / f'{r["id"]}.{r["config"]}.json'
                path.write_text(json.dumps(r,separators=(",",":")), encoding="utf-8")
            if n % 5 == 0: print(n,flush=True)
    for i in configs_used:
        items = [json.loads((folder / f'{r["name"]}.{i}.json').read_bytes()) for r in rows[:opts.count]]
        print(i, Counter(r["outcome"] for r in items), flush=True)


if __name__ == "__main__":
    main()
