"""Reconcile the archived held panel and the individual development trajectories."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP.parents[1]
RUN = EXP / "runs"
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(EXP), str(ROOT / "results/E-0018"), str(ROOT)]
from switch import Model


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def compare(control, candidate):
    a = {r["name"]: r for r in control}
    b = {r["name"]: r for r in candidate}
    assert len(a) == len(control) == len(b) == len(candidate) and a.keys() == b.keys()
    return dict(gained=[n for n in a if b[n]["success"] > a[n]["success"]],
                lost=[n for n in a if b[n]["success"] < a[n]["success"]],
                changed_moves=[n for n in a if b[n]["moves"] != a[n]["moves"]],
                changed_program=[n for n in a if b[n]["program"] != a[n]["program"]])


def scores(panel):
    return dict(maps=len(panel), successes=sum(r["success"] for r in panel),
                successful_steps=sum(r["steps"] for r in panel if r["success"]),
                switched=sum(r["switch_at"] is not None for r in panel),
                services={k: sum(r[k] for r in panel) for k in ("refuels", "repairs")})


torch.set_num_threads(1)
assert digest(RUN/"K-LOCK/split.json") == read(RUN/"K-LOCK/result.json")["sha"]
held = read(RUN/"K-LOCK/split.json")["held"]
lookup = {}
for part in ("K01p", "K01t-b-0", "K01t-b-1"):
    for r in rows(RUN/part/"maps.jsonl"):
        assert r["index"] not in lookup
        lookup[r["index"]] = r
panel = [lookup[i] for i in held]
assert len(set(held)) == len({r["name"] for r in panel}) == len(panel) == 200
official = read(RUN/"K03/result.json")
x = torch.as_tensor(np.asarray([r["x"] for r in panel], np.float32))
held_rows, attainable, held_statistics = {}, {}, {}
for count in (4, 16):
    weight = RUN/f"K02t-{count}"/"frozen.pt"
    assert digest(weight) == read(weight.parent/"result.json")["sha"]
    net = Model().eval()
    net.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        predicted = net(x).argmax(-1).tolist()
    selected = [r["programs"][i] for r, i in zip(panel, predicted, strict=True)]
    assert selected == rows(RUN/"K03"/f"selected-{count}.jsonl")
    ceiling = {r["name"] for r in panel if any(v["success"] for v in r["programs"][:count])}
    stat = scores(selected)
    declared = official["arms"][str(count)]
    assert (stat["successes"],stat["successful_steps"],stat["switched"],len(ceiling)) == tuple(
        declared[k] for k in ("score", "steps", "switched", "ceiling"))
    held_statistics[count] = dict(**stat, ceiling=len(ceiling), sha=digest(weight))
    held_rows[count], attainable[count] = selected, ceiling
constants = [sum(r["programs"][j]["success"] for r in panel) for j in range(4)]
assert constants == official["constants"] and attainable[4] <= attainable[16]
newly_reachable = sorted(attainable[16]-attainable[4])
assert sorted(official["additional"]) == newly_reachable

baselines = rows(RUN/"K00r/episodes.jsonl")
constant_dev = [scores([r for r in baselines if r["program"]==j]) for j in range(4)]
assert [s["maps"] for s in constant_dev] == [100]*4
warm = {c: rows(RUN/"K04"/f"selector-{c}.jsonl") for c in (4,16)}
dev_panels = {i: rows(RUN/"K06"/f"rl-{i:02}.jsonl") for i in (16,32,64)}
measured = dict(held_constants=constants, held=held_statistics, held_additional=newly_reachable,
                held_pair=compare(held_rows[4],held_rows[16]), dev_constants=constant_dev,
                warm={c:scores(p) for c,p in warm.items()}, warm_pair=compare(warm[4],warm[16]),
                rl={i:dict(**scores(p), vs_warm=compare(warm[16],p)) for i,p in dev_panels.items()},
                k03_sha=digest(RUN/"K03/result.json"), k04_sha=digest(RUN/"K04/scores.jsonl"),
                k06_sha=digest(RUN/"K06/scores.jsonl"), verifier_sha=digest(Path(__file__)))
with (OUT/"comparisons.json").open("x", encoding="utf-8") as file:
    json.dump(measured,file,indent=2)
for label, row in (("T02 held 16-4",measured["held_pair"]), ("K04 dev 16-4",measured["warm_pair"]),
                   ("K06 u64-K04 16",measured["rl"][64]["vs_warm"])):
    print(label, {k:len(v) for k,v in row.items()})
