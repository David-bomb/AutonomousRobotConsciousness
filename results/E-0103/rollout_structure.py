"""После сбора разделить реально исправимые первые решения по геометрии и исходам."""
from collections import Counter
from pathlib import Path

from frontier_data import FOLDER
from maze.grid import destination, wave
from policy_impl import MOVES
from protocol import course, digest, read
from rollout_values import OUT


def main():
    dataset=read(OUT/"data.json")
    bank={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    counts=Counter()
    parents=set()
    by_kind={}
    by_family={}
    first_examples={}
    for tid,row in sorted(bank.items()):
        file=OUT/"maps"/(tid+".json")
        cases=read(file)["cases"]
        grid=tuple(row["grid"])
        goal=course.locate(grid,"B")
        distances={p:d for p,d,_ in wave(grid,[goal])}
        for case in cases:
            wins=[a for a,r in enumerate(case["rides"]) if r["success"]]
            old=case["greedy"]
            if not wins or old in wins:
                continue
            parents.add(tid)
            env=course.CourseRide(row)
            for c in case["prefix"]:
                assert not env.step(int(c))[1]
            pos=env.env.position
            dst=[destination(grid,pos,m) for m in MOVES]
            lower=[n is not None and distances[n]==distances[pos]-1 for n in dst]
            facts=dict(points=1,old_bumps=int(dst[old] is None),old_shortens_geometry=int(lower[old]),
                       winning_bump_possible=int(any(dst[a] is None for a in wins)),
                       all_winners_must_move=int(all(dst[a] is not None for a in wins)),
                       no_winning_action_shortens_geometry=int(not any(lower[a] for a in wins)),
                       all_winners_move_off_geodesic=int(all(dst[a] is not None and not lower[a] for a in wins)),
                       unique_successful_first_action=int(len(wins)==1))
            for acc in (counts,by_kind.setdefault(case["kind"],Counter()),by_family.setdefault(row["family"],Counter())):
                acc.update(facts)
            if facts["all_winners_move_off_geodesic"] and row["family"] not in first_examples:
                first_examples[row["family"]]=dict(task=tid,point=case["index"],source=digest(file),old=old,winning_actions=wins,
                    distance=distances[pos],after={str(a):distances[dst[a]] for a in wins},
                    observed_finishes={str(a):dict(steps=case["rides"][a]["steps"],refuels=case["rides"][a]["refuels"],repairs=case["rides"][a]["repairs"]) for a in wins})
    assert counts["points"]==dataset["totals"]["correctable"]
    course.register(OUT/"structure.json",dict(data=digest(OUT/"data.json"),script=digest(Path(__file__)),parents=len(parents),
       denominator="States where original greedy first action lost and at least one of eight first actions followed by the same frozen greedy actor won. Geometry refers to the first move and ignores stock, not proof of global detour necessity.",
       counts=counts,by_kind=by_kind,by_family=by_family,examples=first_examples))
    print("Correctable training points",dict(counts),"parents",len(parents),flush=True)


if __name__=="__main__":
    main()
