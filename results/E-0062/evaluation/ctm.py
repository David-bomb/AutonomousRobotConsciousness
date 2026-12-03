"""Verify the stored two-decision counterexamples directly from each scenario's payoffs."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path

EXP = Path("C:/Users/David/University/Diplom/results/E-0062")
data = EXP / "runs/CT-M-result.json"
report = json.loads(data.read_bytes())
examples = []
for name, record in report["examples"].items():
    worlds = [[[Fraction(value) for value in options] for options in states]
              for states in record["utilities"]]
    groups = [g["worlds"] for g in record["groups"]]
    assert sorted(w for group in groups for w in group) == list(range(len(worlds)))
    rows = [options for states in worlds for options in states]

    def best_shared(rows):
        return max(map(sum, zip(*rows, strict=True)))

    opened = best_shared(rows) / len(rows)
    observed = sum(best_shared([r for w in group for r in worlds[w]]) for group in groups) / len(rows)
    oracle = sum(map(max, rows)) / len(rows)
    action = record["action"]
    actual = [float(v) for v in (opened, observed, oracle)]
    expected = [record[k][action] for k in ("open", "contingent", "clair")]
    assert max(abs(p-q) for p,q in zip(actual, expected)) < 1e-6 and opened <= observed <= oracle
    examples.append(dict(example=name, action=action, values=actual,
                         open_gap=float(observed-opened), oracle_gap=float(oracle-observed)))

assert {e["example"] for e in examples if e["open_gap"]>1e-5} >= {"open"}
assert {e["example"] for e in examples if e["oracle_gap"]>1e-5} >= {"clair"}
out = dict(source=hashlib.sha256(data.read_bytes()).hexdigest(), examples=examples,
           terminal_mixture=report["terminal_mixture"], survival=report["reviewer_survival"],
           raw_native_pairs_reported=report["native_pairs"])
assert out["terminal_mixture"] == -9 and max(map(sum, zip(*out["survival"]))) == 1
with (EXP / "evaluation/ct-m-reductions.json").open("x", encoding="utf-8") as file:
    json.dump(out, file, indent=2)
print(examples)
