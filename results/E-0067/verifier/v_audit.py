"""V-AUDIT-1. Recount T01 evidence, dev outcomes and physical RL updates."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = HERE.parent / "runs"
BANK = ROOT / "results/E-0020/train-t01/train.jsonl"
BANK_SHA = "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
sys.path[:0] = [str(HERE.parent), str(ROOT / "results/E-0018"), str(ROOT)]


def read(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8-sig").splitlines()]


def single(stage, name):
    return json.loads((RUN / stage / name).read_bytes())


def train_panel():
    if sha256(BANK.read_bytes()).hexdigest() != BANK_SHA:
        raise ValueError("T01 hash mismatch")
    bank = read(BANK)
    split = single("W-LOCK", "split.json")
    assert set(split) == {"fit", "tune", "held", "rl"}
    groups = defaultdict(list)
    for i, row in enumerate(bank):
        groups[row["family"]].append(i)
    for j, family in enumerate(sorted(groups)):
        ordered = sorted(groups[family], key=lambda i: sha256(("67001/" + bank[i]["name"]).encode()).digest())
        assert [split[k][j] for k in ("fit", "tune", "held", "rl")] == [ordered[:80], ordered[80:90], ordered[90:110], ordered[110:]]
    return bank, split


def audit_w02():
    import numpy as np
    import torch
    from policy_impl import Model
    torch.set_num_threads(1)
    bank, split = train_panel()
    n = single("W01p", "budget.json")["per_family"]
    subset = {i: k for k in ("fit", "tune", "held") for fam in split[k] for i in (fam[:n] if k == "fit" else fam)}
    by_id = {}
    for stage in ("W01p", "W01t"):
        for r in read(RUN / stage / "observations.jsonl"):
            i = r["i"]
            assert (r["name"], r["family"]) == (bank[i]["name"], bank[i]["family"])
            by_id.setdefault(i, []).append(r)
    assert set(by_id) == set(subset)
    m = Model().eval().requires_grad_(False)
    m.load_state_dict(torch.load(RUN / "W02t/frozen.pt", map_location="cpu", weights_only=True))
    result = defaultdict(Counter)
    for i, observations in by_id.items():
        assert len(observations) == len({r["t"] for r in observations}) == 5
        fam = bank[i]["family"]
        counts = result[subset[i] + "/" + fam]
        counts["maps"] += 1
        counts["views"] += len(observations)
        usable = [r for r in observations if r["available"]]
        counts["eligible"] += len(usable)
        counts["eligible_maps"] += bool(usable)
        if subset[i] != "held" or not usable:
            continue
        base = torch.tensor([r["base"] for r in usable], dtype=torch.float32)
        truth = np.array([r["good"] for r in usable], dtype=bool)
        js = np.arange(len(usable))
        original = base.argmax(-1).numpy()
        counts["baseline_correct"] += int(truth[js, original].sum())
        for option in ("x", "equal"):
            feats = torch.tensor([r[option] for r in usable], dtype=torch.float32)
            predicted = m(feats, base)[0].argmax(-1).numpy()
            changed, valid = predicted != original, truth[js, predicted]
            counts[option + "_correct"] += int(valid.sum())
            counts[option + "_changes"] += int(changed.sum())
            counts[option + "_wrong_changes"] += int((changed & ~valid).sum())
            counts[option + "_changed_maps"] += bool(changed.any())
            counts[option + "_wrong_changed_maps"] += bool((changed & ~valid).any())
    author = single("W02t", "held.json")
    agreement = {}
    for group in ("baffles", "other"):
        totals = Counter()
        for role_fam, counts in result.items():
            role, family = role_fam.split("/")
            if role == "held" and ((group == "baffles") == (family == "baffles")):
                totals.update(counts)
        checks = {"samples": "views", "maps": "maps", "eligible": "eligible", "eligible_maps": "eligible_maps",
                  "changed_maps": "x_changed_maps", "wrong_changed_maps": "x_wrong_changed_maps"}
        checks.update({k: k for k in ("baseline_correct", "x_correct", "equal_correct", "x_changes",
                                         "equal_changes", "x_wrong_changes", "equal_wrong_changes")})
        agreement[group] = {k: (totals[v], author[group].get(k, 0)) for k, v in checks.items()}
    match = all(v == w for group in agreement.values() for v, w in group.values())
    return dict(exact_match=match, statistics=dict(result), comparisons=agreement, fit_per_family=n)


def summaries(stage):
    scores = read(RUN / stage / "scores.jsonl")
    summary = {}
    for score in scores:
        rows = read(RUN / stage / (score["tag"] + ".jsonl"))
        assert len(rows) == len({r["name"] for r in rows}) == 100
        assert all(r["steps"] == len(r["moves"]) and all(c in "01234567" for c in r["moves"]) for r in rows)
        counts = Counter(r["family"] for r in rows)
        assert set(counts.values()) == {10} and len(counts) == 10
        fam = {k: sum(r["success"] for r in rows if r["family"] == k) for k in counts}
        step_sum = sum(r["steps"] for r in rows if r["status"] == "SUCCESS")
        successes = sum(fam.values())
        assert all(bool(r["success"]) == (r["status"] == "SUCCESS") for r in rows)
        assert (fam, step_sum, successes) == (score["families"], score["success_steps"], score["success"])
        summary[score["tag"]] = dict(finishes=successes, success_steps=step_sum, by_family=fam,
            stops=Counter(r["status"] for r in rows), maps_with_changes=sum(bool(r["changed"]) for r in rows),
            maps_eligible=sum(bool(r["eligible"]) for r in rows), changes=sum(r["changed"] for r in rows),
            eligible=sum(r["eligible"] for r in rows), total_steps=sum(r["steps"] for r in rows))
    return summary


def dev(stage):
    scores = summaries(stage)
    options = ["gain-0.5", "gain-1.0"] if stage == "W03" else ["rl-08", "rl-16", "rl-32"]
    assert set(scores) == (set(options) | ({"equal"} if stage == "W03" else set()))
    best = min(options, key=lambda tag: (-scores[tag]["finishes"], scores[tag]["success_steps"], options.index(tag)))
    sel = single(stage, "selection.json")
    tag = "gain-" + str(sel["gain"]) if stage == "W03" else f'rl-{sel["u"]:02}'
    match = tag == best and sel["sha"] == sha256((RUN / stage / "frozen.pt").read_bytes()).hexdigest()
    return dict(exact_match=match, scores=scores, selected=best, baseline=summaries("W00"))


def rl():
    bank, split = train_panel()
    allowed = {bank[i]["name"]: bank[i]["family"] for group in split["rl"] for i in group}
    batches = defaultdict(list)
    updates = []
    for tag in ("W04p", "W04t"):
        updates.extend(read(RUN / tag / "updates.jsonl"))
        for pair in read(RUN / tag / "episodes.jsonl"):
            a, b = pair["train"], pair["control"]
            assert a["name"] == b["name"] and a["family"] == b["family"] == allowed[a["name"]]
            for record in (a, b):
                assert record["steps"] == len(record["moves"])
                assert record["reward"] == float(record["status"] == "SUCCESS") - .0005 * min(record["steps"], 200)
            assert pair["advantage"] == a["reward"] - b["reward"]
            batches[pair["u"]].append((a["name"], a["family"] == "baffles", pair["advantage"],
                                        a["eligible"], b["eligible"], a["success"], b["success"]))
    assert sorted(batches) == [s["u"] for s in updates] == list(range(1, 33))
    for paired in batches.values():
        assert len(paired) == len({r[0] for r in paired}) == 12 and sum(r[1] for r in paired) == 4
    assert all(r["device"].startswith("cuda") and r["peak"] <= .45 * 1024**3 for r in updates)
    influenced = [r["u"] for r in updates if min(r["gradient"], r["weights"], r["physical_probability"]) > 0]
    return dict(exact_match=bool(influenced), pairs=sum(map(len, batches.values())), nonzero_updates=influenced,
                paired_fins=[sum(p[j] for batch in batches.values() for p in batch) for j in (5, 6)],
                gpu=updates[0]["gpu"], peak=max(r["peak"] for r in updates), updates=updates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("W02", "W03", "W04", "W05"))
    stage = parser.parse_args().stage
    report = audit_w02() if stage == "W02" else rl() if stage == "W04" else dev(stage)
    with (HERE / f"V-AUDIT-1-{stage}.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("statistics", "updates")}))
    sys.exit(not report["exact_match"])
