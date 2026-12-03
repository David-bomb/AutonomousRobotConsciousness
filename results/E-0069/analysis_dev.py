"""Postprocess saved E69 dev results. No environment is instantiated."""
from collections import Counter
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent / "runs"
DEV = RUN / "ST69-DEV"
OFFSETS = ((0,-1), (1,0), (0,1), (-1,0), (1,-1), (1,1), (-1,1), (-1,-1))


def rows(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def reversal_tail(record):
    if len(record["moves"]) < 12:
        return False
    a = [OFFSETS[int(k)] for k in record["moves"][-12:]]
    return "#" not in record["events"][-12:] and all(
        x == -xx and y == -yy for (x,y),(xx,yy) in zip(a,a[1:]))


def main():
    selection = json.loads((DEV / "selection.json").read_bytes())
    raw = rows(DEV / "episodes.jsonl")
    assert len(raw) == len({r["id"] for r in raw}) == 600
    tables = {"initial": rows(RUN / "ST69-00/initial.jsonl")}
    for b in (8,16,24):
        for arm in ("integral","single"):
            tag = f"{arm}-{b:02}"
            tables[tag] = rows(DEV / (tag + ".jsonl"))
    comparisons = {}
    for a, b in [("initial", "integral-24"), ("initial", "single-24"), ("single-24", "integral-24")]:
        counts, examples = Counter(), []
        for left, right in zip(tables[a], tables[b], strict=True):
            assert left["name"] == right["name"]
            counts["changed_tapes"] += left["moves"] != right["moves"]
            diff = right["success"] - left["success"]
            counts["gains"] += diff > 0
            counts["losses"] += diff < 0
            if diff:
                examples.append({"name": left["name"], "before": left["status"], "after": right["status"]})
        comparisons[f"{a}_to_{b}"] = {"counts": counts, "changed_outcomes": examples}
    candidates = {}
    for tag, table in tables.items():
        assert len(table) == len({r["name"] for r in table}) == 100
        family = Counter()
        for row in table:
            family[row["family"]] += row["success"]
        sub = [r for r in raw if r["id"].startswith(tag + "-")]
        if tag == "initial":
            sub = rows(RUN / "ST69-00/episodes.jsonl")
        failure = [r for r in sub if not r["success"]]
        candidates[tag] = dict(wins=sum(family.values()), families=family, stops=Counter(r["status"] for r in table),
            successful_steps=sum(r["steps"] for r in table if r["success"]), steps=sum(r["steps"] for r in table),
            changed_vs_G05_on_visited_views=sum(r["changed"] for r in sub),
            losses_with_final_12_reversing_moves=sum(map(reversal_tail, failure)),
            failures=len(failure), reversal_example=next((r["name"] for r in failure if reversal_tail(r)), None))
    with (RUN / "dev-analysis.json").open("x", encoding="utf-8") as file:
        json.dump({"selection":selection, "candidates":candidates, "comparisons":comparisons}, file, indent=2)


if __name__ == "__main__":
    main()
