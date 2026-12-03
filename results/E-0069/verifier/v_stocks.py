"""V69-MATH-1. Exhaust all allowed initial stocks on fixed event tapes."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def consume(tape, fuel, health):
    """Events are entered symbols; '#' is a blocked command with no service."""
    for step, event in enumerate(tape, 1):
        fuel -= 1
        if step % 2 == 0:
            health -= 1
        if event == "F":
            fuel = 100
        if event == "R":
            health = 100
        if event == "B":
            return "SUCCESS", step
        if fuel == 0:
            return "EMPTY", step
        if health == 0:
            return "BROKEN", step
    return "LIMIT", len(tape)


def rectangle(tape):
    maximum, end = consume(tape, 100, 100)
    if maximum != "SUCCESS":
        return None
    prefix = tape[:end]
    fuel_event = next(i for i, c in enumerate(prefix, 1) if c in "FB")
    repair_event = next(i for i, c in enumerate(prefix, 1) if c in "RB")
    return fuel_event, (repair_event + 1) // 2


def oracle():
    cases = {"other_service_tie": ".FB", "both_depleted_at_goal": ".B", "repair_at_tie": ".R.B",
             "odd_repair": "..R..B", "odd_repair_phase_after": "FFR" + "F" * 199 + "B",
             "station_bump_no_reset": "F" + "#" * 100 + "B", "limit": "..R.F",
             "max_fails_after_refuel": "F" + "." * 100 + "B",
             "both_types": "F.R.B", "no_sites": "." * 65 + "B"}
    report = {}
    for name, tape in cases.items():
        bounds = rectangle(tape)
        stops = Counter()
        disagreements = []
        for f, h in product(range(1, 101), repeat=2):
            status, end = consume(tape, f, h)
            predicted = bounds is not None and f >= bounds[0] and h >= bounds[1]
            if predicted != (status == "SUCCESS"):
                disagreements.append([f, h, status, end])
            stops[status, end] += 1
        report[name] = dict(tape=tape, maximum=consume(tape, 100, 100), lower=bounds,
                            statuses=[dict(status=s, at=t, starts=n) for (s, t), n in sorted(stops.items())],
                            disagreements=disagreements)
    joint = {name: sum(consume(".FB", *p)[0] == "SUCCESS" for p in points) / 2
             for name, points in {"same": [(1, 1), (3, 3)], "opposite": [(1, 3), (3, 1)]}.items()}
    return dict(cases=report, correlated=joint, pass_all=all(not r["disagreements"] for r in report.values())
                and joint == {"same": .5, "opposite": 0.})


if __name__ == "__main__":
    result = oracle()
    with Path(__file__).with_name("V69-MATH-1-oracle.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
    raise SystemExit(not result["pass_all"])
