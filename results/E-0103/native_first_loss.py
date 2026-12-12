"""Разобрать уже сохранённые исходные поездки по первой физически необратимой ошибке."""
from collections import defaultdict
from pathlib import Path
from statistics import median

from achieved34_train import OUT as TRAIN
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from protocol import DEV, HERE, course, digest, read
from service_first_loss import OUT as VALIDATION, Reachability, snapshot

OUT=HERE/"native-first-loss"


def classify(row,record):
    ride=course.CourseRide(row)
    sim=ride.env
    solver=Reachability(sim.level.grid,sim.level.goal,sim.limit,sim.health_period)
    path=[snapshot(sim)]
    for i,c in enumerate(record["commands"],1):
        next_state=solver.step(path[-1],int(c))
        assert ride.step(int(c))[1]==(i==record["steps"])
        path.append(snapshot(sim))
        assert next_state==path[-1]
    assert ride.record()==record and solver.can(path[0]) and solver.can(path[-1])==bool(record["success"])
    if record["success"]:
        return dict(win=True)
    lo,hi=0,len(path)-1
    while lo+1<hi:
        mid=(lo+hi)//2
        if solver.can(path[mid]): lo=mid
        else: hi=mid
    state=path[lo]
    p=state[0]
    q=path[hi][0]
    viable=[a for a in range(8) if solver.can(solver.step(state,a))]
    used=int(record["commands"][lo])
    assert viable and used not in viable
    earlier={st[0] for st in path[:lo+1]}
    alternatives={solver.step(state,a)[0] for a in viable}
    services_before=any(x[0]!=y[0] and solver.grid[y[0][1]][y[0][0]] in "FR" for x,y in zip(path[:lo],path[1:lo+1]))
    reference=course.CourseRide(row)
    seen=set()
    for c in record["commands"][:lo]:
        seen.add(reference.view())
        assert not reference.step(int(c))[1]
    assert snapshot(reference.env)==state
    return dict(win=False,step=hi,terminal_step=record["steps"],at_start=lo==0,early=hi<=4,
                before_service=not services_before,wall=p==q,repeated_view=reference.view() in seen,
                continued_previous=lo>0 and used==int(record["commands"][lo-1]),
                toward_goal=solver.distance[q]<solver.distance[p],only_away=all(solver.distance[n]>solver.distance[p] for n in alternatives),
                only_seen=alternatives<=earlier,only_unseen=alternatives.isdisjoint(earlier),
                selected_revisited=q in earlier,viable_count=len(viable),fuel=state[2],health=state[3])


def summarize(cases):
    failed=[c for c in cases if not c["win"]]
    flags=("at_start","early","before_service","wall","repeated_view","continued_previous","toward_goal",
           "only_away","only_seen","only_unseen","selected_revisited")
    return dict(maps=len(cases),failures=len(failed),wins=len(cases)-len(failed),
                counts={k:sum(c[k] for c in failed) for k in flags},
                medians={k:median(c[k] for c in failed) if failed else None for k in ("step","terminal_step","viable_count")})


def main():
    report=read(VALIDATION/"result.json")
    assert report["brute_force_states"]==960
    native=read(FOLDER/"train.json")["native"]
    held=read(FOLDER/"probe.json")["native"]
    dev=[course.enriched(r) for r in course.assess_rows("dev")]
    dev_file=PARENT/"dev/rides.json"
    held_file=HERE/"achieved34-profile/held34.json"
    spec=dict(code=digest(Path(__file__)),solver=digest(HERE/"service_first_loss.py"),checks=digest(VALIDATION/"result.json"),
              train=digest(TRAIN/"result.json"),held=digest(held_file),dev_tape=digest(dev_file),dev_bank=digest(DEV),
              donor=digest(PARENT/"weights.pt"),design="Describe the existing native greedy tapes separately for train960, held40 and released dev100. Index the first action after which no physical continuation can still finish. Record whether it bumped, repeated a full view or direction, entered a visited cell, and whether every still viable alternative required backtracking, moving away or visiting unseen space. Recover original native states solely from already frozen commands. No alternate policy rides, optimization, or use of dev action labels.")
    course.register(OUT/"registration.json",spec)
    archive=read(TRAIN/"result.json")["labels"]
    held_by={r["name"]:r for r in read(held_file)}
    dev_by={r["name"]:r for r in read(dev_file)}
    summary={}
    for split,rows in (("train",native),("held",held),("dev",dev)):
        cases=[]
        by_family=defaultdict(list)
        for row in rows:
            if (HERE/"verified-target.json").exists(): return
            name=row["name"]
            if split=="train":
                f=TRAIN/"cases"/(row["task_id"]+".json")
                assert digest(f)==archive[row["task_id"]]["tape"]
                record=read(f)["greedy"]
            else:
                record=(held_by if split=="held" else dev_by)[name]
            assert name==record["name"]
            file=OUT/split/(name+".json")
            if not file.exists():
                course.register(file,classify(row,record))
            case=read(file)
            cases.append(case)
            by_family[row["family"]].append(case)
        summary[split]=dict(all=summarize(cases),family={f:summarize(group) for f,group in by_family.items()})
        assert summary[split]["all"]["wins"]=={"train":279,"held":11,"dev":34}[split]
        course.register(OUT/(split+".json"),summary[split])
        print(split,summary[split]["all"],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=summary))


if __name__=="__main__":
    main()
