"""Compare independent A03 commands with initial A00 and selected S."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs"


def moves(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    tapes = {r["name"]:r["moves"] for r in rows}
    assert len(rows) == len(tapes) == 100
    return tapes


ours = moves(HERE / "V72-A03-1/episodes.jsonl")
selection = json.loads((HERE / "V72-A03-1-selection.json").read_bytes())
tag = f'rl-{selection["S"]["update"]:03}.jsonl'
result = {}
for label, path in (("A00", RUN / "A00/zero.jsonl"), ("S", RUN / "A02-S" / tag)):
    other = moves(path)
    assert ours.keys() == other.keys()
    differences = {}
    for name in ours:
        if ours[name] != other[name]:
            common = min(len(ours[name]),len(other[name]))
            first = next((i for i in range(common) if ours[name][i] != other[name][i]), common)
            differences[name] = dict(tick_from_zero=first, a_steps=len(ours[name]), other_steps=len(other[name]))
    result[label] = dict(identical=100-len(differences), different= differences)
with (HERE / "V72-A03-1-commands.json").open("x", encoding="utf-8") as file:
    json.dump(result,file,indent=2)
print(json.dumps(result))
