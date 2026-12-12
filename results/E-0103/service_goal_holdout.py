"""Подготовить независимые от поведения агента этапные пары для обязательных сервисных объездов."""
from collections import Counter, defaultdict, deque
from pathlib import Path
import random

from frontier_data import FOLDER, register_row, shape
from maze.grid import destination, wave
from maze.interface import Move
from protocol import HERE, course, digest, read
from service_achieved_goals import OUT as BANK, geodesic_arrivals

OUT=HERE/"service-goal-holdout"


def task(row,pos,geo,kind):
    grid=[list(s) for s in row["grid"]]
    x,y=course.locate(row["grid"],"B")
    grid[y][x]="."
    grid[pos[1]][pos[0]]="B"
    return register_row(dict(row,name=f"{row['name']}-service-held-{kind}-{pos[0]}-{pos[1]}",parent=row["name"],
                             grid=["".join(s) for s in grid],shortest=geo))


def witness(row):
    grid=tuple(row["grid"])
    start,goal=(course.locate(grid,c) for c in "AB")
    remain={p:d for p,d,_ in wave(grid,[goal])}
    period=course.CourseRide(row).env.health_period
    expected=row["feasible_length"]
    queue=deque([(start,row["fuel"],row["health"],"")])
    alive=defaultdict(list)
    while queue:
        p,f,h,route=queue.popleft()
        j=len(route)+1
        if j>expected: continue
        for i,move in enumerate(Move):
            step=destination(grid,p,move)
            n=p if step is None else step
            if j+remain[n]>expected: continue
            cmd=route+str(i)
            tile="." if step is None else grid[n[1]][n[0]]
            if n==goal:
                env=course.CourseRide(row)
                for t,a in enumerate(cmd,1): assert env.step(int(a))[1]==(t==len(cmd))
                r=env.record()
                assert r["success"] and r["steps"]==len(cmd)==expected and r["services"]
                return r
            nf=100 if tile=="F" else f-1
            nh=100 if tile=="R" else h-int(j%period==0)
            if min(nf,nh)<=0: continue
            bucket=alive[n,j%period]
            if any(of>=nf and oh>=nh for of,oh in bucket): continue
            bucket.append((nf,nh))
            queue.append((n,nf,nh,cmd))
    raise AssertionError("Native feasible length did not admit an independently replayed witness")


def match(row,support):
    dist,safe=geodesic_arrivals(row)
    horizon=min(row["fuel"],row["health"]*course.CourseRide(row).env.health_period)
    floor={p for p,d in dist.items() if row["grid"][p[1]][p[0]]=="." and horizon<d<=max(support)}
    by_length=defaultdict(list)
    for p in sorted(floor&safe): by_length[dist[p]].append(p)
    hard=sorted(floor-safe)
    rng=random.Random("E103-independent-service-validation/"+row["geometry"])
    rng.shuffle(hard)
    count=0
    for p in hard[:96]:
        h=task(row,p,dist[p],"hard")
        if h is None: continue
        count+=1
        f=h["feasible_length"]
        assert f>dist[p]
        if not min(support)<=f<=max(support): continue
        choices=[q for d in range(f-2,f+3) for q in by_length.get(d,()) if min(support)<=d<=max(support)]
        if not choices: continue
        rng.shuffle(choices)
        q=min(choices,key=lambda q:abs(dist[q]-f))
        s=task(row,q,dist[q],"safe")
        assert s is not None and s["feasible_length"]==dist[q]
        return dict(hard_cells=len(hard),checked_feasible=count,pair=dict(hard=h,safe=s,length_gap=abs(dist[q]-f)),
                    verification={k:witness(r) for k,r in (("hard",h),("safe",s))})
    return dict(hard_cells=len(hard),checked_feasible=count,pair=None)


def main():
    previous=read(BANK/"inventory.json")
    assert not previous["eligible"] and previous["totals"]["probe"]["counts"]["pairs"]==0
    train={k:[] for k in ("hard","safe")}
    pairs={}
    train_geometry=set()
    support=set()
    for tid,sha in sorted(previous["cases"]["train"].items()):
        file=BANK/"train"/(tid+".json")
        assert digest(file)==sha
        for p in read(file)["pairs"]:
            group=[]
            for kind in train:
                row=p[kind]["task"]
                train[kind].append(row)
                train_geometry.add(shape(row["grid"]))
                group.append(row["task_id"])
                support.add(row["feasible_length"])
            pairs.setdefault(tid,[]).append(dict(zip(train,group,strict=True)))
    assert len(pairs)==78 and len(train["hard"])==len(train["safe"])==140
    spec=dict(code=digest(Path(__file__)),train_inventory=digest(BANK/"inventory.json"),held=digest(FOLDER/"probe.json"),
              training_pairs=140,training_parents=78,length_support=[min(support),max(support)],
              design="Keep the 140 actually driven training pairs. The former behavior-dependent held builder yielded zero pairs. For a new prospective skill check construct one pair per eligible held geometry independently of either agent's actions or scores. Keep each original held A, walls, stations and stocks. Seed-shuffle up to 96 floor goals with no resource-safe geodesic; find a physically feasible goal and a nearby-in-feasible-length safe-geodesic goal requiring service, difference <=2. Restrict both lengths to the observed training support. Recompute native shortest length and verify by independent breadth-first physical search plus replay. The witness files and rewards never enter policy training, only held task definitions are exported to the evaluator. This separate stage selection deliberately does not require the baseline to have solved a task.",
              gate="Require at least eight independent held geometries across three families. Evaluate the unchanged online34 on every frozen pair and report actual finish denominators before comparing curricula. Train only if the hard variant trails the safe one by >=10 points on the 140 training pairs and has no higher completion rate on the independent held pairs.")
    course.register(OUT/"registration.json",spec)
    held={k:[] for k in train}
    ids={}
    families=Counter()
    counts=Counter()
    fixed={shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    for row in sorted(read(FOLDER/"probe.json")["native"],key=lambda r:r["task_id"]):
        if (HERE/"verified-target.json").exists(): return
        tid=row["task_id"]
        assert row["geometry"] not in train_geometry|fixed
        path=OUT/"cases"/(tid+".json")
        if not path.exists(): course.register(path,dict(task=tid,**match(row,support)))
        d=read(path)
        p=d["pair"]
        counts.update(parents=1,candidate_cells=d["hard_cells"],any_feasible=d["checked_feasible"]>0)
        if p is None: continue
        families[row["family"]]+=1
        counts.update(pairs=1,exact=p["length_gap"]==0)
        ids[tid]={}
        for k in held:
            target=p[k]
            assert shape(target["grid"])==row["geometry"] and target["fuel"]==row["fuel"] and target["health"]==row["health"]
            held[k].append(target)
            ids[tid][k]=target["task_id"]
    course.register(OUT/"train.json",train)
    course.register(OUT/"probe.json",held)
    course.register(OUT/"pairs.json",dict(registration=digest(OUT/"registration.json"),train=digest(OUT/"train.json"),
                    probe=digest(OUT/"probe.json"),train_pairs=pairs,held_pairs=ids,counts=counts,families=families,
                    eligible=len(ids)>=8 and len(families)>=3))
    print("Independently constructed native held service pairs",dict(counts),dict(families),flush=True)


if __name__=="__main__": main()
