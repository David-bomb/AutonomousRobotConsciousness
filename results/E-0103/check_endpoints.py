"""Проверить эквивалентность физических задач, порядок групп и восстановление расписания."""
from collections import Counter
from pathlib import Path
import pickle

from endpoint_course import EndpointSchedule, VARIANTS
from endpoint_data import OUT, SIDES, physical
from frontier_data import FOLDER, shape
from parent_course import ParentSchedule
from parent_tasks import OUT as PARENTS
from protocol import HERE, SEED, course, digest, read


def main():
    pools=read(HERE/"train-pools.json")
    bank=read(FOLDER/"train.json")
    pools.update(bank)
    pools.update(read(OUT/"train.json"))
    all_rows={r["task_id"]:r for pool in pools.values() for r in pool}
    spec=read(OUT/"tasks.json")
    proof=read(OUT/"witness.json")
    ids_by_side={side:{} for side in SIDES}
    for group in spec["parents"].values():
        for case in group:
            original=all_rows[case["native"]]
            basis=proof[case["native"]]
            for i,(l,r) in enumerate(zip(case["prefix"],case["suffix"],strict=True)):
                p,s=all_rows[l],all_rows[r]
                n=basis["lengths"][i]
                assert n==p["feasible_length"]==s["feasible_length"]<original["feasible_length"]
                assert course.locate(p["grid"],"A")==course.locate(original["grid"],"A")
                assert course.locate(s["grid"],"B")==course.locate(original["grid"],"B")
                for row in (p,s):
                    assert row["geometry"]==shape(row["grid"])==original["geometry"]
                    for y,line in enumerate(original["grid"]):
                        for x,t in enumerate(line):
                            if t in "FR#":
                                assert row["grid"][y][x]==t
                    assert (row["fuel"],row["health"])==(original["fuel"],original["health"])
                assert physical(p,basis["route"][:n]) and physical(s,basis["route"][-n:])
                for side,tid in (("prefix",l),("suffix",r)):
                    ids_by_side[side][tid]=(case["parent"],i)
    schedules=[EndpointSchedule(pools,SEED) for v in VARIANTS]
    for s,v in zip(schedules,VARIANTS,strict=True):
        s.begin_block({"course":v})
    seen=Counter()
    retry=next(iter(ids_by_side["suffix"]))
    clones=[]
    for turn in range(2200):
        if turn==731:
            clones=[pickle.loads(pickle.dumps(s)) for s in schedules]
        if turn%10==9:
            for s in [*schedules,*clones]:
                s.weak.add(retry)
        actual=[s.next() for s in schedules]
        if clones:
            assert [s.next() for s in clones]==actual
        (a,ak),(b,bk)=actual
        if turn%10<6:
            k=ids_by_side["suffix"][a]
            assert ids_by_side["prefix"][b]==k and ak==bk
            seen[k]+=1
        else:
            assert (a,ak)==(b,bk)
            if turn%10==9:
                assert (a,ak)==(retry,"retry")
    assert len(seen)==550 and set(seen.values())<={2,3}
    dec=PARENTS/"decisions/preflight.json"
    for variant in ("parent-uniform","parent-frontier"):
        parent=ParentSchedule(pools,SEED)
        parent.begin_block(dict(course=variant,levels_file=dec.name,levels_sha=digest(dec)))
        for i in range(317):
            parent.next()
        clone=pickle.loads(pickle.dumps(parent))
        assert [parent.next() for i in range(733)]==[clone.next() for i in range(733)]
    course.register(OUT/"schedule-check.json",dict(driver=digest(HERE/"endpoint_course.py"),tasks=digest(OUT/"tasks.json"),
                    script=digest(Path(__file__)),paired_draws=2200,matched_cells=len(seen),physical_replays=2*len(seen),
                    checkpoint="Both endpoint schedules matched live originals after serialization. Both parent schedules also checked for 733 draws."))
    print("Physical replays",len(seen)*2,"paired scheduled draws",2200,flush=True)


if __name__=="__main__":
    main()
