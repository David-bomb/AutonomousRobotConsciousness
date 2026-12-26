"""Training-only interventions at slack zero and one, starting every trip at A."""
import argparse
import json
import torch

from clone_wave4 import HERE, MOVES, SOURCE, env_for
from first_refuel import mandatory
from fuel_gate import gate
from global_atlas import parent
from grouped_search import clone
from late_opportunities import advance, Status
from maze.grid import destination


def collect(i, row):
    initial = env_for(row)
    grid = initial.level.grid
    field = initial._lengths["F"]
    records = {}
    changes = [[] for _ in range(5)]
    pending = [(initial, (None, None), bytearray(), list(range(5)))]
    while pending:
        env, pair, log, arms = pending.pop()
        while env.status == Status.RUNNING:
            v = env.view
            ranking = parent().adjust(v, pair)
            own = int(ranking.argmax())
            split = {}
            slack = v.fuel - v.fuel_distance
            active = v.fuel_distance > 0 and slack in (0, 1) and mandatory(v)
            if active:
                exits_far = gate(v, 1, True)
                points = [destination(grid, v.position, m) for m in MOVES]
                after = [field[p or v.position] for p in points]
                safe = [a for a,p in enumerate(points) if p is not None and after[a] <= v.fuel-1]
                down = [a for a in safe if after[a] < v.fuel_distance]
            for arm in arms:
                a = own
                if active and arm and (arm != 1 or exits_far):
                    candidates = safe
                    trigger = after[own] > v.fuel-1
                    if arm == 3:
                        candidates = down
                        trigger = after[own] >= v.fuel_distance
                    elif arm == 4 and down:
                        candidates = down
                    if trigger and candidates:
                        a = max(candidates, key=lambda j: ranking[j])
                        changes[arm].append([env.steps,own,a,v.fuel,v.fuel_distance,after[own],after[a],bool(exits_far)])
                split.setdefault(a, []).append(arm)
            groups = list(split.items())
            for a, ids in groups[1:]:
                alternate = clone(env)
                previous = advance(alternate,a)
                path = log.copy()
                path.append(a)
                pending.append((alternate, previous, path, ids))
            a, arms = groups[0]
            log.append(a)
            pair = advance(env,a)
        for arm in arms:
            records[arm] = dict(actions=log.hex(),outcome=env.status.name,refuels=env.refuels,
                                repairs=env.repairs,changes=changes[arm])
    original = json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]
    assert all(records[0][k] == original[k] for k in ("actions","outcome"))
    if original["outcome"] == "SUCCESS":
        assert all(records[k]["actions"] == original["actions"] and not changes[k] for k in (1,2,4))
    return dict(index=i,geometry=row["geometry"],arms=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("begin", type=int)
    p.add_argument("end", type=int)
    args = p.parse_args()
    assert 0 <= args.begin < args.end <= 600
    torch.set_num_threads(1)
    raw = SOURCE.read_bytes().splitlines()
    folder = HERE/"first-refuel-oracle-trips"
    folder.mkdir(exist_ok=True)
    for i in range(args.begin,args.end):
        path = folder/f"{i:05}.json"
        if not path.exists():
            tmp = path.with_suffix(".partial")
            tmp.write_text(json.dumps(collect(i,json.loads(raw[i])),separators=(",",":")),encoding="utf8")
            tmp.replace(path)
        if (i+1-args.begin)%50 == 0:
            print(i+1,flush=True)
