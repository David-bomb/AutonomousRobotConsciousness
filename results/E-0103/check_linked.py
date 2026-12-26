"""Проверка одинакового состава и разных соседей в расписаниях вложенных учебных стартов."""
from collections import Counter
import pickle
from pathlib import Path

from linked_course import FOLDER, OUT, LinkedSchedule
from protocol import HERE, SEED, course, digest, read


def main():
    menu=read(OUT/"tasks.json")
    inventory=read(OUT/"paired-inventory.json")
    assert menu["inventory"]==digest(OUT/"paired-inventory.json") and menu["train"]==digest(FOLDER/"train.json")
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    selected=Counter()
    witnesses=0
    steps=0
    for band,families in menu["pairs"].items():
        for family,pairs in families.items():
            items={(x["inner"],x["outer"]):x for x in inventory["verified"][band][family]}
            assert len(pairs)==menu["width"] and len({rows[p["inner"]]["geometry"] for p in pairs})==len(pairs)
            for pair in pairs:
                assert set(pair)=={"inner","outer"}
                k,v=pair["inner"],pair["outer"]
                witness=items[k,v]
                assert rows[k]["geometry"]==rows[v]["geometry"] and rows[k]["family"]==rows[v]["family"]==family
                for tid,actions in ((k,witness["route"][witness["inner_start"]:]),(v,witness["route"])):
                    env=course.CourseRide(rows[tid])
                    for j,action in enumerate(actions,1):
                        _,done=env.step(int(action))
                        assert done==(j==len(actions))
                    assert env.record()["status"]=="SUCCESS" and len(actions)==env.shortest
                    steps+=len(actions)
                    selected[tid]+=1
                    witnesses+=1
    assert witnesses==600
    a,b=(LinkedSchedule(bank,SEED) for _ in range(2))
    a.begin_block({"course":"linked-continuous"})
    b.begin_block({"course":"linked-crossed"})
    epoch=Counter()
    first_retry=next(iter(sorted(selected)))
    for i in range(75):
        group_a=[a.next() for _ in range(8)]
        group_b=[b.next() for _ in range(8)]
        assert Counter(group_a)==Counter(group_b)
        for j in (0,4):
            w,x,y,z=(rows[t] for t,kind in group_a[j:j+4])
            v,k,m,n=(rows[t] for t,kind in group_b[j:j+4])
            assert w["geometry"]==x["geometry"] and y["geometry"]==z["geometry"] and w["geometry"]!=z["geometry"]
            assert v["geometry"]!=k["geometry"] and m["geometry"]!=n["geometry"]
            assert [r["task_id"] for r in (w,z,y,x)]==[r["task_id"] for r in (v,k,m,n)]
        epoch.update(t for t,kind in group_a)
        a.weak.add(first_retry)
        b.weak.add(first_retry)
        assert [a.next(),a.next()]==[b.next(),b.next()]
    assert epoch==selected
    for obj in (a,b):
        for _ in range(3):
            obj.next()
        other=pickle.loads(pickle.dumps(obj))
        assert [obj.next() for _ in range(97)]==[other.next() for _ in range(97)]
    report=dict(driver=digest(HERE/"linked_course.py"),script=digest(Path(__file__)),tasks=digest(OUT/"tasks.json"),
                physical_witnesses=witnesses,witness_commands=steps,distinct_tasks=len(selected),core_groups=sum(epoch.values()),
                matched_cycle_slots=750,exact_resume=True,source="released training maps and native physics")
    course.register(OUT/"schedule-check.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
