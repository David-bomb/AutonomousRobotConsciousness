"""Реконструкция повторов полного разрешённого наблюдения по замороженным лентам."""
from collections import Counter
from pathlib import Path

from protocol import HERE, course, digest, read


def inspect(folder, layout):
    tape = folder / "dev/rides.json"
    records = read(tape)
    assert len(records) == len(layout) == 100
    assert {r["name"] for r in records} == set(layout)
    totals = Counter()
    gaps = Counter()
    details = []
    for row in records:
        ride = course.CourseRide(layout[row["name"]])
        actions = [int(a) for a in row["commands"]]
        seen = {}
        first = None
        positions = []
        for step, action in enumerate(actions):
            observation = ride.view()
            positions.append(ride.env.position)
            if observation in seen:
                before, previous_action = seen[observation]
                assert action == previous_action
                if first is None:
                    first = (before, step)
            else:
                seen[observation] = (step, action)
            ride.step(action)
        assert ride.record() == row
        if first is None:
            kind = "finished" if row["success"] else "failed_without_visible_repeat"
            totals[kind] += 1
            continue
        before, after = first
        period = after - before
        cycle = actions[before:after]
        assert not row["success"]
        assert all(a == cycle[i % period] for i, a in enumerate(actions[before:]))
        stationary = len(set(positions[before:after+1])) == 1
        kind = "stationary" if stationary else "moving_cycle"
        totals[kind] += 1
        totals["commands_from_first_recurrence"] += len(actions) - after
        gaps[str(period)] += 1
        details.append(dict(name=row["name"], first=before, repeated=after, period=period,
                            commands=cycle, remaining=len(actions)-after, kind=kind))
    return dict(tape=digest(tape), totals=totals, periods=gaps, cycles=details)


def main():
    candidates = ("baselines/grpo-95002","runs/llds-g32-grpo-s95002/65536",
                  "runs/grpo-g32-grpo-s95002/65536","runs/grpo-g32-grpo-s95002/262144",
                  "runs/llds-g32-grpo-s95002/262144")
    layout = {r["name"]:course.enriched(r) for r in course.assess_rows("dev")}
    outcomes = {c:inspect(HERE / c, layout) for c in candidates}
    course.register(HERE/"observation-cycles.json",dict(script=digest(Path(__file__)), runs=outcomes))
    for name, outcome in outcomes.items():
        print(name, dict(outcome["totals"]), dict(outcome["periods"]), flush=True)


if __name__ == "__main__":
    main()
