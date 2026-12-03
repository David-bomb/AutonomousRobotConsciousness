"""Recount H-X coverage and Brier and H-D/H-F named physical outcomes."""
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def held():
    maps = rows(RUN / "H-X/maps.jsonl")
    assert len({r["name"] for r in maps}) == len(maps)
    labels = [e for r in maps for e in r["labels"]]
    ok = [e for e in labels if e["reason"] == "ok"]
    ambiguous = [e for e in ok if len(set(e["broad"])) > 1]
    assert all(e["inside_type"] == (e["true_kind"] in e["broad"]) for e in ok)
    def brier(e, arm):
        probs = e[arm]["p"]
        assert len(probs) == 3 and abs(sum(probs) - 1) < 1e-8
        return sum((p - (k == e["true_kind"])) ** 2 for k,p in enumerate(probs))
    rates = {arm:mean(brier(e, arm) for e in ambiguous) if ambiguous else None for arm in ("order", "unordered")}
    return dict(maps=len(maps), views=len(labels), accepted=len(ok), reset=sum(e["reset"] for e in ok),
                starts_enclosed=sum(e["inside_start"] for e in ok), types_enclosed=sum(e["inside_type"] for e in ok),
                coverage=len(ok)/len(labels), ambiguous=len(ambiguous), brier=rates)


def physical():
    scores = {}
    panels = {}
    for phase in ("H00/episodes", "H-D/order", "H-D/unordered", "H-F/ppo"):
        data = rows(RUN / (phase+".jsonl"))
        panels[phase] = {r["name"] for r in data}
        assert len(data) == len(panels[phase]) == 100
        assert all(r["steps"] == len(r["moves"]) and r["success"] == (r["status"] == "SUCCESS") for r in data)
        scores[phase] = {r["name"] for r in data if r["success"]}
    assert all(names == panels["H00/episodes"] for names in panels.values())
    paired = {}
    for label, proposed, baseline in (("order_vs_unordered","H-D/order","H-D/unordered"),
                                      ("ppo_vs_order","H-F/ppo","H-D/order"),
                                      ("ppo_vs_initial","H-F/ppo","H00/episodes")):
        paired[label] = dict(gained=sorted(scores[proposed] - scores[baseline]), 
                             lost=sorted(scores[baseline] - scores[proposed]))
    return dict(finishes={k:len(v) for k,v in scores.items()}, pairs=paired)


if __name__ == "__main__":
    stage, = sys.argv[1:]
    result = {"held":held, "physical":physical}[stage]()
    with (HERE/f"V68-REPEAT-1-{stage}.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result))
