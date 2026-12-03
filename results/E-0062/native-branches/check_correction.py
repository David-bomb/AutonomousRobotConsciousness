import copy
import json
from pathlib import Path
from branch_checks import check_support, choose_command


def panel(count):
    episodes, forks = [], []
    for i in range(count):
        name = f"synthetic-{i}"
        baseline = dict(status="EMPTY", success=0, steps=1, refuels=0, repairs=0, moves="3")
        alternative = dict(baseline, status="SUCCESS" if i < 4 else "EMPTY", success=int(i < 4), moves="1")
        episodes.append(dict(baseline, name=name))
        forks.append(dict(name=name, step=0, observation={"position": (0, 0)}, base=3, open=1,
                          contingent=1, branches={3: baseline, 1: alternative}, prefix_refuels=0, prefix_repairs=0))
    return episodes, forks


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "runs"
    count = 0
    for base in range(8):
        for advice in range(8):
            for value, expected in ((-1, base), (0, min(base, advice)), (1, advice)):
                assert choose_command(base, advice, value) == expected
                count += 1
    with (out / "CT06-TIE.json").open("x", encoding="utf-8") as file:
        json.dump({"cases": count, "matched": count}, file)
    evidence = {str(n): check_support(*panel(n)) for n in (16, 32)}
    assert not evidence["16"]["admitted"] and evidence["32"]["admitted"]
    episodes, forks = panel(16)
    wrong = copy.deepcopy(forks)
    wrong[0]["branches"][1]["steps"] = 2
    for key, sample in (("bad_length", wrong), ("duplicate", forks + forks[:1])):
        try:
            check_support(episodes, sample)
        except ValueError as exc:
            evidence[key] = str(exc)
        else:
            raise AssertionError(key)
    with (out / "CT06-GATE-M.json").open("x", encoding="utf-8") as file:
        json.dump(evidence, file, indent=2)
