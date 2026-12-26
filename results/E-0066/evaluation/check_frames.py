"""Reconcile preregistered axis contrasts from saved physical trajectories, without an environment."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BR = HERE.parent
RESULTS = BR.parent
REFERENCES = {
    "I": ("E-0020/itinerary/runs/I02/rl-08.jsonl", "8f6606c9252f9d82ee74c006b8531cb40f633322f03805868428b218ba7459a9"),
    "G": ("E-0021/conditional/runs/G05-u12-dev.jsonl", "ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"),
}
FIELDS = ("family", "success", "moves", "status", "steps", "refuels", "repairs")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def table(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    result = {r["name"]: r for r in rows}
    assert len(result) == len(rows) == 100
    assert all(r["steps"] == len(r["moves"]) and bool(r["success"]) == (r["status"] == "SUCCESS") for r in rows)
    return result


def compare(rows, base):
    assert set(rows) == set(base)
    gains = sum(bool(r["success"]) and not base[k]["success"] for k, r in rows.items())
    losses = sum(not r["success"] and bool(base[k]["success"]) for k, r in rows.items())
    steps = sum(r["steps"] for r in rows.values() if r["success"])
    changed = sum(r["moves"] != base[k]["moves"] for k, r in rows.items())
    return dict(score=sum(r["success"] for r in rows.values()), success_steps=steps,
                gains=gains, losses=losses, changed=changed)


def audit(phase):
    assert phase in ("S01", "S02")
    run = BR/"runs"/phase
    summary = json.loads((run/"summary.json").read_bytes())
    report = {}
    for engine, (relative, hash_expected) in REFERENCES.items():
        path = RESULTS/relative
        assert digest(path) == hash_expected
        original = table(path)
        keys = [f"{engine}-g{g}" if phase == "S01" else f"{engine}-D4-h{g}" for g in range(8)]
        if phase == "S02":
            keys.append(f"{engine}-C4")
        tabs = [table(run/(key+".jsonl")) for key in keys]
        comparisons = []
        first_ties = []
        for idx, (tag, tab) in enumerate(zip(keys, tabs)):
            cmp = compare(tab, original)
            native = summary[tag]
            assert cmp["score"] == native["score"] and cmp["success_steps"] == native["success_steps"]
            assert all(cmp[k] == len(native[k]) for k in ("gains", "losses", "changed"))
            for k, r in tab.items():
                assert len(r["moves"]) == len(r["ties"]) == len(r["near"])
                assert all(1 <= int(t) <= int(n) <= 8 for t, n in zip(r["ties"], r["near"]))
                if phase == "S01" and idx == 0:
                    assert all(r[f] == original[k][f] for f in FIELDS)
                if phase == "S02" and 0 < idx < 8 and r["moves"] != tabs[0][k]["moves"]:
                    ref = tabs[0][k]
                    j = next(j for j, (a, b) in enumerate(zip(r["moves"], ref["moves"])) if a != b)
                    assert r["ties"][:j+1] == ref["ties"][:j+1] and int(r["ties"][j]) >= 2
                    first_ties.append((idx, j))
            comparisons.append(cmp)
        scores = [q["score"] for q in comparisons[:8]]
        any_s = sum(any(tab[k]["success"] for tab in tabs[:8]) for k in original)
        all_s = sum(all(tab[k]["success"] for tab in tabs[:8]) for k in original)
        published = summary[engine+"-aggregate"]
        assert scores == published["scores"] and (any_s,all_s) == (published["any_success"],published["all_success"])
        report[engine] = dict(comparisons=dict(zip(keys,comparisons)), score_range=[min(scores),max(scores)],
                              union_success=any_s, intersection_success=all_s, reference_sha256=hash_expected,
                              trajectory_sha256={k:digest(run/(k+".jsonl")) for k in keys},
                              first_divergence_ties=len(first_ties))
        if phase == "S01":
            diag = [x for r in tabs[0].values() for x in r["diagnostic"]]
            assert all(bool(x["difference"]) == (len(set(x["actions"])) > 1) for x in diag)
            assert all(x["only_tie_choice"] == (x["difference"] and not x["maximum_sets_differ"]) for x in diag)
            report[engine]["native_archive_exact"] = len(original)
            report[engine]["common_views"] = len(diag)
            report[engine]["common_view_actions_differ"] = sum(x["difference"] for x in diag)
            report[engine]["common_view_only_tie"] = sum(x["only_tie_choice"] for x in diag)
    report["source_sha256"] = digest(Path(__file__))
    report["author_summary_sha256"] = digest(run/"summary.json")
    with (HERE/(phase+"-audit.json")).open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps({arm:[report[arm]["score_range"], report[arm]["first_divergence_ties"]] for arm in REFERENCES}))


if __name__ == "__main__":
    audit(sys.argv[1])
