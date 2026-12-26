"""Проверить, чему научился онлайн-GRPO на пути от 38 к 39 и дальше."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from early_family39 import LEADER, PARENT
from frontier_data import FOLDER
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from side_passage_student_outcomes import OUT as PREP_RIDES
from train_policy_drift import network

OUT = HERE / "leader39-native-track"
BUDGETS = (4096, 16384, 65536, 131072)


def main():
    torch.set_num_threads(1)
    roots = {b: LEADER.parent / str(b) for b in BUDGETS}
    prep = read(PREP_RIDES / "result.json")["models"]["prior"]
    pools = read(FOLDER / "train.json")
    rows = {"train": pools["native"], "held": read(FOLDER / "probe.json")["native"]}
    native = {r["task_id"] for r in rows["train"]}
    bands = {r["task_id"]: band for band, tasks in pools.items() for r in tasks}
    # A short-start row can have the same physical identity as an original start.
    # In that case the full native geometry, stocks and goal take precedence.
    bands.update(dict.fromkeys(native, "native"))
    assert len(native) == 960 and len(rows["held"]) == 40
    learned = LEADER.parent / "groups.jsonl"
    course.register(OUT / "registration.json", dict(
        code=digest(Path(__file__)), inputs=digest(FOLDER / "train.json"), held=digest(FOLDER / "probe.json"),
        parent=digest(PARENT / "weights.pt"), parent_rides=digest(PREP_RIDES / "result.json"),
        groups=digest(learned), weights={b:digest(f / "weights.pt") for b,f in roots.items()},
        design="Follow the same first-seed native-simulator online GRPO from prep38 through all four "
               "registered checkpoints. Report actual group/command exposure by physical task identity and "
               "number of native parents ever sampled. Separate groups with a binary finish contrast from "
               "different within-success rewards. At each checkpoint drive ordinary frozen greedy train960 and "
               "held40 from original A, with a single native observation and no intervention. Count gains and "
               "losses versus parent38 and preceding checkpoint, using the same ordered maps. Stratify native "
               "training outcomes by whether the exact starting task has already been used for online learning. "
               "Use existing dev and stage records only to state their separate scores."))
    groups = [json.loads(line) for line in learned.read_text(encoding="utf-8").splitlines()]
    reports = {}
    for b,f in roots.items():
        if (HERE / "verified-target.json").exists():
            return
        s = read(f / "summary.json")
        used = groups[:s["groups"]]
        assert s["weights"] == digest(f / "weights.pt") and used[-1]["commands"] == s["commands"]
        counts = defaultdict(Counter)
        seen = set()
        for g in used:
            band = bands.get(g["task"], "earlier-skill")
            group = g["rides"]
            steps = sum(x["steps"] for x in group)
            assert len(group) == 4 and sum(x["success"] for x in group) == g["wins"]
            counts[band].update(groups=1, steps=steps, mixed=0 < g["wins"] < 4,
                                wins=g["wins"], varied=g["varying"])
            if band == "native":
                seen.add(g["task"])
        assert sum(c["steps"] for c in counts.values()) == s["commands"]
        net = network(f / "weights.pt")
        totals = defaultdict(Counter)
        files = {}
        for split, tasks in rows.items():
            for i in range(0, len(tasks), 20):
                if (HERE / "verified-target.json").exists():
                    return
                part = tasks[i:i+20]
                rel = Path(split) / f"{i:04d}.json"
                initial = PREP_RIDES / "prior" / rel
                assert digest(initial) == prep["files"]["prior/"+rel.as_posix()]
                before = initial if not reports else OUT / str(BUDGETS[BUDGETS.index(b)-1]) / rel
                dest = OUT / str(b) / rel
                if not dest.exists():
                    course.register(dest, rides(net, part, 0., SEED))
                files[rel.as_posix()] = digest(dest)
                for r, p, a, z in zip(part, read(initial), read(before), read(dest), strict=True):
                    assert r["name"] == p["name"] == a["name"] == z["name"]
                    strata = [split]
                    if split == "train":
                        strata.append("native-presented" if r["task_id"] in seen else "native-unseen-in-online")
                    for k in strata:
                        totals[k].update(n=1, parent=p["success"], previous=a["success"], won=z["success"],
                                         gain_parent=z["success"] and not p["success"],
                                         lose_parent=p["success"] and not z["success"],
                                         gain_previous=z["success"] and not a["success"],
                                         lose_previous=a["success"] and not z["success"],
                                         commands=z["steps"], bumps=z["bumps"])
        assert totals["train"]["parent"] == 305 and totals["held"]["parent"] == 13
        assert totals["native-presented"]["n"] == len(seen)
        reports[str(b)] = dict(frozen=digest(f / "summary.json"), dev=s["dev"], stage=s["stage"], updates=s["updates"],
                               groups=counts, distinct_native=len(seen), native=totals, files=files)
        print("Native trajectory after online", b, "dev",s["dev"], "960/40",
              totals["train"]["won"],totals["held"]["won"],"exposure",len(seen), dict(counts["native"]), flush=True)
    course.register(OUT / "result.json", dict(registration=digest(OUT / "registration.json"), budgets=reports))


if __name__ == "__main__":
    main()
