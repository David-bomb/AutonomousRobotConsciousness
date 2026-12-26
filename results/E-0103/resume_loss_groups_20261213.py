"""Пересечение первого необратимого шага и роли обслуживания без переобучения."""
from collections import Counter,defaultdict
from pathlib import Path
from protocol import DEV, HERE, course, digest, read
from service_skills_maps import freeze, OUT
from resume_audit_20261213 import REPORT
from maze.grid import wave

ANALYSIS=HERE/"native-loss-order"


def main():
    before=read(ANALYSIS/"registration.json")
    assert before["dev"]==digest(DEV) and before["train"]==digest(OUT/"train-pools.json")
    cats=read(HERE/"service-analysis-20261213/definitions.json")
    assert cats["dev"]==before["dev"]
    results={}
    for split,rows in [("train",read(OUT/"train-pools.json")["native"]),("dev",[course.enriched(x) for x in course.assess_rows("dev")])]:
        summary=defaultdict(Counter)
        for row in rows:
            name=row["name"]
            t=read(ANALYSIS/split/(name+".json"))
            env=course.CourseRide(row)
            assert t["name"]==name and env.shortest==t["shortest"]
            d=next(dist for p,dist,_ in wave(tuple(row["grid"]),[env.env.position]) if p==env.env.level.goal)
            assert d==row["shortest"] and d<=env.shortest
            kind="optional" if d<=min(row["fuel"],env.env.health_period*row["health"]) else ("on_path" if d==env.shortest else "detour")
            if split=="dev": assert kind==cats["maps"][name]["kind"]
            c=summary[kind]
            c.update(n=1,wins=t["success"])
            if t["success"]: continue
            c.update(failures=1,first_three=int(t["lost_at"]<=3),before_first_service=int(not t["had_service"]),
                single_open_option=int(t["choices"]==1),service_next_required=int(t["service_forced"]),
                repeated_while_feasible=int(t["order"]=="repeat_before_loss"),
                stuck_while_feasible=int(t["order"]=="repeat_before_loss" and t["period"]==1),
                loss_bump=int(t["loss_distance"]=="bump"),away=int(t["loss_distance"]=="further"))
        assert sum(c["wins"] for c in summary.values())==read(ANALYSIS/(split+".json"))["finished"]
        print(split,dict(summary),flush=True)
        results[split]=summary
    freeze(REPORT/"loss-groups.json",dict(code=digest(Path(__file__)),source=digest(ANALYSIS/"crosscheck.json"),results=results))


if __name__=="__main__":
    main()
