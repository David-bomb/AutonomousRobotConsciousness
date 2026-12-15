"""Сравнить длительность случайного предпочтения одного действия при учебном сборе."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import random

import numpy as np
import torch

from early_family39 import LEADER
from frontier_data import FOLDER
from paired_excursion_cost import OUT as SHORTENED
from policy_impl import batch, encode
from protocol import HERE, course, digest, read
from side_passage_native_decisions import OUT as BANK
from train_policy_drift import network

OUT = HERE / "leader39-exploration"
ARMS = ("per-step", "four-steps", "whole-ride")
N = 32


@torch.inference_mode()
def collect(net, row, tid):
    seed = int.from_bytes(sha256(("E103/gumbel39/" + tid).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    tasks = [(arm, j) for arm in ARMS for j in range(N)]
    envs = {key:course.CourseRide(row) for key in tasks}
    live = tasks.copy()
    cache = {}
    step = 0
    noises = {}
    while live:
        # Draw the entire row even if some siblings ended; each (trial, native time) stays paired.
        now = rng.gumbel(size=(N, 8))
        noises["per-step"] = now
        if step % 4 == 0:
            noises["four-steps"] = now
        if step == 0:
            noises["whole-ride"] = now
        views = [envs[key].view() for key in live]
        fresh = list(dict.fromkeys(v for v in views if v not in cache))
        for i in range(0, len(fresh), 32):
            part = fresh[i:i+32]
            logits = net(*batch([encode(v) for v in part], "cpu")).double().numpy() / .25
            cache.update(zip(part, logits, strict=True))
        remaining = []
        for key, view in zip(live, views, strict=True):
            arm, j = key
            move = int(np.argmax(cache[view] + noises[arm][j]))
            if not envs[key].step(move)[1]:
                remaining.append(key)
        live = remaining
        step += 1
    result = {arm:[envs[arm,j].record() for j in range(N)] for arm in ARMS}
    for j in range(N):
        assert len({result[arm][j]["commands"][0] for arm in ARMS}) == 1
    return result


def main():
    torch.set_num_threads(1)
    rows = {r["task_id"]:r for r in read(FOLDER / "train.json")["native"]}
    known = read(BANK / "result.json")["cases"]
    missing = sorted(rows.keys() - known.keys())
    assert len(known) == 771 and len(missing) == 189
    merged = set(read(SHORTENED / "result.json")["independent"])
    split = defaultdict(list)
    for tid in missing:
        split[rows[tid]["family"]].append(tid)
    pilot = sorted(t for family, ids in sorted(split.items()) for t in
                   random.Random("E103/gumbel39/pilot/"+family).sample(ids, min(7,len(ids))))
    weights = LEADER / "weights.pt"
    proof = read(LEADER / "dev-native-cpu-replay.json")
    assert proof["all_records_equal"] and proof["weights"] == digest(weights) and proof["dev"] == 39
    course.register(OUT / "registration.json", dict(
        code=digest(Path(__file__)), weights=proof["weights"], source=digest(FOLDER / "train.json"),
        bank=digest(BANK / "result.json"), paired_prefix=digest(SHORTENED / "result.json"),
        pilot=pilot, rest=sorted(set(missing)-set(pilot)), device="frozen CPU collection", temperature=.25,
        design="On the 189 native train maps outside the 771 confirmed A-to-B bank, compare 32 independent rides "
               "per arm with exactly matching first actions. At every physical time draw 32 iid vectors of eight "
               "standard Gumbels. The control redraws each time, the second freezes each vector for four commands, "
               "the third retains the first for the complete ride. Add to frozen actor logits/T before argmax. "
               "No geometry, stocks, return, valid-action mask, search, or planner influences the draw. Report first16 "
               "and full32 on the same samples. Verify each distinct winning tape from original A. First sample up "
               "to seven unmastered maps per family. Expand if at least three new original geometries across two "
               "families finish under any arm in the pilot. Only consider extra preparation if at least 15 original "
               "parents outside 771 and the earlier paired-prefix bank finish across three families. This is purely "
               "supplementary data collection, never a GRPO likelihood or evaluation-time exploration rule."))
    net = network(weights)
    wins = {arm: {} for arm in ARMS}
    scores = defaultdict(Counter)
    files = {}
    for stage, ids in (("pilot",pilot), ("rest",sorted(set(missing)-set(pilot)))):
        if stage == "rest" and not read(OUT / "pilot.json")["expand"]:
            break
        for tid in ids:
            if (HERE / "verified-target.json").exists():
                return
            row = rows[tid]
            f = OUT / "cases" / (tid+".json")
            if not f.exists():
                course.register(f, collect(net, row, tid))
            files[tid] = digest(f)
            data = read(f)
            verified = set()
            for arm, episodes in data.items():
                assert arm in ARMS and len(episodes) == N
                assert all(r["name"] == row["name"] and r["shortest"] == row["feasible_length"] for r in episodes)
                for n in (16,32):
                    sub = episodes[:n]
                    num = sum(r["success"] for r in sub)
                    scores[f"{arm}-{n}"].update(maps=1, solved=bool(num), wins=num, rides=n,
                                                commands=sum(r["steps"] for r in sub))
                for r in episodes:
                    if not r["success"]:
                        continue
                    if r["commands"] not in verified:
                        env = course.CourseRide(row)
                        for k,cmd in enumerate(r["commands"], 1):
                            assert env.step(int(cmd))[1] == (k == r["steps"])
                        assert env.record() == r
                        verified.add(r["commands"])
                    previous = wins[arm].get(tid)
                    if previous is None or (r["steps"],r["commands"]) < (previous["steps"],previous["commands"]):
                        wins[arm][tid] = r
        union = set().union(*(v.keys() for v in wins.values()))
        if stage == "pilot":
            families = sorted({rows[t]["family"] for t in union})
            course.register(OUT / "pilot.json", dict(maps=len(ids), solved=sorted(union), families=families,
                            scores=scores, expand=len(union)>=3 and len(families)>=2))
            print("Persistent exploration pilot",len(ids),len(union),families,flush=True)
    new = union - merged
    families = Counter(rows[t]["family"] for t in new)
    course.register(OUT / "result.json", dict(registration=digest(OUT / "registration.json"), maps=len(files),
                    cases=files, scores=scores, best=wins, new_beyond_771_and_prefixes=sorted(new), families=families,
                    training_eligible=len(new)>=15 and len(families)>=3))
    print("Physical native exploration",len(files),{a:len(w) for a,w in wins.items()},len(new),flush=True)


if __name__ == "__main__":
    main()
