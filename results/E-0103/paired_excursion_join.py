"""Проверить, дают ли пересечения двух собственных незавершённых поездок новый исходный финиш."""
from collections import Counter
from pathlib import Path

from frontier_data import FOLDER
from protocol import HERE, course, digest, read
from reverse_native_expansion import OUT as BANK
from reverse_own_traces import OPPOSITE, reversed_row
from reverse_unreached_exploration import OUT as TAPES
from second_policy_attribution import OUT as STUDENTS

OUT = HERE / "paired-excursion-join"


def positions(row, ride):
    env = course.CourseRide(row)
    cells = [env.env.position]
    for i, cmd in enumerate(ride["commands"], 1):
        assert env.step(int(cmd))[1] == (i == ride["steps"])
        cells.append(env.env.position)
    assert env.record() == ride
    return cells


def try_join(row, forward, backward, f_cells, b_cells):
    first = {}
    for j, p in enumerate(b_cells):
        first.setdefault(p, j)
    meet = next(((i, first[p]) for i, p in enumerate(f_cells)
                 if p in first and p not in (f_cells[0], b_cells[0])), None)
    if meet is None:
        return None
    i, j = meet
    env = course.CourseRide(row)
    ended = False
    for k, c in enumerate(forward["commands"][:i], 1):
        ended = env.step(int(c))[1]
        assert env.env.position == f_cells[k]
        if ended:
            assert k == i
            break
    if not ended:
        for k in range(j, 0, -1):
            if b_cells[k] == b_cells[k-1]:
                continue
            assert env.env.position == b_cells[k]
            ended = env.step(OPPOSITE[int(backward["commands"][k-1])])[1]
            assert env.env.position == b_cells[k-1]
            if ended:
                break
    assert ended
    return dict(forward_steps=i, back_steps=j, meeting=f_cells[i], native=env.record())


def main():
    paired = read(TAPES / "result.json")
    bank = read(BANK / "data.json")
    students = read(STUDENTS / "result.json")
    ids = sorted(set(paired["cases"]) - set(bank["selected"]))
    assert len(ids) == 189 and len(bank["selected"]) == 46 and bank["coverage"]["maps"] == 771
    spec = dict(driver=digest(Path(__file__)), train=digest(FOLDER/"train.json"), paired=digest(TAPES/"result.json"),
                bank=digest(BANK/"data.json"), students=digest(STUDENTS/"result.json"), maps=ids,
                design="Use all 189 actual training maps still lacking an observed native completion in the 771-map bank. "
                "For each archived forward rollout and its same-index backwards mate, find the first forward visit to a "
                "shared interior cell (first backward visit on ties). Physically replay the observed forward commands "
                "to this cell at original A, followed by the inverses of actual moved edges of the backward prefix. "
                "Stop at the native terminal. No graph, planner, generated edges, stock-conditioned choice, chained "
                "joins, or search for a different intersection if the first fails. Accept only actual original B "
                "finishes. Audit nested budgets 1+16 and 1+32 and distinguish maps now already finished from A by "
                "the four second-generation students. Only consider extra training data for at least 15 further "
                "parents beyond both existing sources spanning at least three families. No evaluation split involved.")
    course.register(OUT/"registration.json", spec)
    tasks = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    by_name = {v["name"]:k for k,v in tasks.items()}
    greedy = set()
    for model in students["outcomes"].values():
        for name, sha in model["files"].items():
            if "/train/" not in name:
                continue
            f = STUDENTS / name
            assert digest(f) == sha
            greedy.update(by_name[r["name"]] for r in read(f) if r["success"])
    sums = {str(n):Counter() for n in (16,32)}
    files, best, families = {}, {}, Counter()
    for tid in ids:
        if (HERE/"verified-target.json").exists():
            return
        src = TAPES/"cases"/(tid+".json")
        assert digest(src) == paired["cases"][tid] and "train" in tasks[tid]["name"]
        f = OUT/"cases"/(tid+".json")
        if not f.exists():
            orig = tasks[tid]
            rev = reversed_row(orig)
            data = read(src)
            attempts = []
            caches = ({}, {})
            for forward, backward in zip(data["forward"], data["back"], strict=True):
                cells = []
                for row, ride, cache in zip((orig,rev),(forward,backward),caches,strict=True):
                    if ride["commands"] not in cache:
                        cache[ride["commands"]] = positions(row,ride)
                    cells.append(cache[ride["commands"]])
                attempts.append(try_join(orig,forward,backward,*cells))
            assert len(attempts) == 33 and not any(r["success"] for r in data["forward"])
            course.register(f,dict(parent=tid, source=paired["cases"][tid], attempts=attempts))
        files[tid] = digest(f)
        attempts = read(f)["attempts"]
        for n in (16,32):
            eligible = [r for r in attempts[:n+1] if r is not None]
            wins = [r["native"] for r in eligible if r["native"]["success"]]
            sums[str(n)].update(maps=1, paired_trials=n+1, sharing_maps=bool(eligible), sharing_attempts=len(eligible),
                                solved_maps=bool(wins), successes=len(wins), unique_beyond_students=bool(wins and tid not in greedy),
                                physical_commands=sum(r["native"]["steps"] for r in eligible))
            if n==32 and wins:
                best[tid]=min(wins,key=lambda r:(r["steps"],r["commands"]))
                if tid not in greedy:
                    families[tasks[tid]["family"]] += 1
    unique = sorted(set(best)-greedy)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"), summary=sums, cases=files,
                    best=best, independent=unique, families=families, greedy_contemporary=sorted(greedy.intersection(ids)),
                    training_eligible=len(unique)>=15 and len(families)>=3))
    print("Paired-ride intersections", dict(sums["16"]), dict(sums["32"]), dict(families), flush=True)


if __name__ == "__main__":
    main()
