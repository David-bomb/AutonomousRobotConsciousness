"""Сверка достижимости. Старый счётчик учитывает все восемь команд, новый только переходы в другую клетку."""
from collections import Counter
from pathlib import Path
from native_loss_order import OUT,TRAIN
from protocol import HERE,course,read,digest
from service_first_loss import Reachability

OLD=HERE/"irreversible39"


def main():
    before=read(OLD/"result.json")
    assert digest(HERE/"native_loss_order.py")==read(OUT/"registration.json")["code"]
    output=dict(implementation=digest(Path(__file__)),old=digest(OLD/"result.json"),new=digest(OUT/"registration.json"))
    for split,rows in [("train",read(TRAIN)["native"]),("dev",list(course.assess_rows("dev")))]:
        counts=Counter()
        for row in rows:
            name=row["name"]
            src=OLD/split/(name+".json")
            assert digest(src)==before["files"][name]
            prev=read(src)
            x=read(OUT/split/src.name)
            assert x["name"]==name and x["success"]==int(prev["win"])
            counts["checked"]+=1
            if prev["win"]: continue
            assert prev["step"]==x["lost_at"]
            rep=x["first_repeat_after"]
            assert prev["first"].get("repeat")== (None if rep is None else rep+1)
            assert prev["before_service"]== (not x["had_service"])
            counts["failures"]+=1
            if x["order"]=="repeat_before_loss":
                counts["stationary" if x["period"]==1 else "moving"]+=1
            # 8 старых вариантов содержат также команды, оставляющие на прежней клетке.
            e=course.CourseRide(course.enriched(row) if split=="dev" else row).env
            rc=Reachability(e.level.grid,e.level.goal,e.limit,e.health_period)
            st=(tuple(x["position"]),x["lost_at"]-1,prev["fuel"],prev["health"])
            viable=[p for a in range(8) if rc.can(p:=rc.step(st,a))]
            assert len(viable)==prev["viable_count"]
            assert sum(p[0]!=st[0] for p in viable)==x["choices"]
            counts["viable_bump"]+=int(len(viable)>x["choices"])
        output[split]=dict(counts)
        print(split,counts,flush=True)
    course.register(OUT/"crosscheck.json",output)


if __name__=="__main__":
    main()
