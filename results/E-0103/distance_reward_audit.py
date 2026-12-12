"""Разложение шагов Adam по исходам групп в каждом измеренном блоке курса дистанций."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from family_report import HERE, read, sha


def run(parent):
    points = sorted(parent.glob("*/summary.json"), key=lambda f: int(f.parent.name))
    if not points:
        return
    totals = Counter()
    groups = {}
    tape_hash = hashlib.sha256()
    previous_commands = previous_updates = 0
    with (parent / "groups.jsonl").open("rb") as tape:
        for point in points:
            summary = read(point)
            block = {}
            while totals["groups"] < summary["groups"]:
                line = tape.readline()
                tape_hash.update(line)
                entry = json.loads(line)
                rewards = [ride["actual_return"] for ride in entry["rides"]]
                steps = sum(len(ride["commands"]) for ride in entry["rides"])
                wins = sum(r > 0 for r in rewards)
                assert wins == entry["wins"] and entry["accepted"]
                assert entry["commands"] == previous_commands + steps
                adam = entry["updates"] - previous_updates
                expected = 2 * ((steps + 47) // 48)
                assert adam == expected and entry["group"] == totals["groups"] + 1
                varied = min(rewards) != max(rewards)
                assert varied == entry["varying"]
                if 0 < wins < len(rewards):
                    kind = "finish_vs_failure"
                elif varied:
                    kind = "all_finished_different_length"
                elif wins:
                    kind = "identical_success"
                else:
                    kind = "all_failed"
                for record in (block, groups):
                    count = record.setdefault(kind, Counter())
                    count.update(groups=1, commands=steps, adam=adam, rides=len(rewards), wins=wins)
                    count["groups_with_gradient"] += entry["max_grad"] > 1e-8
                totals.update(groups=1, commands=steps, adam=adam)
                previous_commands = entry["commands"]
                previous_updates = entry["updates"]
            assert (totals["commands"], totals["adam"]) == (summary["commands"], summary["updates"])
            result = dict(branch=parent.name, budget=summary["config"]["budget"], tape_prefix=tape_hash.hexdigest(),
                          weights=summary["weights"], script=sha(Path(__file__)), block=block, cumulative=groups)
            target = HERE/"family-frontier"/"reward-audit"/parent.name/point.parent.name/"counts.json"
            if target.exists():
                assert read(target) == result
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(".tmp")
                temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
                temp.replace(target)
        print(parent.name, totals, groups, flush=True)


if __name__ == "__main__":
    for parent in sorted((HERE/"runs").glob("grpo-g4-grpo-s95002-family-*")):
        run(parent)
