"""Сложность учебных групп. Запасы и проверка достижимости остаются вне агента."""
from collections import Counter
from pathlib import Path
from statistics import median

from protocol import course, digest, read
from maze.grid import destination
from maze.interface import Move
from service_pair_deadlines import oracle
from service_skills_maps import OUT

DEST=OUT/"pilot-audit"


def counts(x):
    row=course.CourseRide(x)
    start=row.env.position
    period=row.env.health_period
    grid=tuple(x["grid"])
    length,dist=oracle(x)
    assert period==2 and length(start,x["fuel"],x["health"],0)==x["feasible_length"]
    # Считаем только разрешённые перемещения. Заблокированные команды исключены.
    choices=0
    feasible=0
    closer=0
    direct=0
    for move in Move:
        p=destination(grid,start,move)
        if p is None: continue
        choices+=1
        tile=grid[p[1]][p[0]]
        f=100 if tile=="F" else x["fuel"]-1
        h=100 if tile=="R" else x["health"]
        ok=length(p,f,h,1) is not None
        feasible+=ok
        if dist[p]<dist[start]:
            closer+=1
            direct+=ok
    assert 1<=feasible<=choices and closer>0
    return dict(moves=choices,feasible=feasible,toward=closer,toward_feasible=direct)


def margins(x,witness):
    # Запас до исходных сроков обслуживания по кратчайшему сертифицированному маршруту.
    sim=course.CourseRide(x)
    limits={"F":x["fuel"],"R":x["health"]*sim.env.health_period}
    first={}
    for i,cmd in enumerate(witness,1):
        sim.step(int(cmd))
        a,b=sim.env.position
        tile=x["grid"][b][a]
        if tile in limits: first.setdefault(tile,i)
        if len(first)==len(x["required"]): break
    assert "".join(first)==x["required"]
    return min(limits[k]-v for k,v in first.items())


def main():
    witnesses=read(OUT/"witnesses.json")
    reports={}
    for split in ("train","validation"):
        path=OUT/(split+".json")
        by_band={}
        data=read(path)
        for band in range(1,5):
            rows=[x for group in data.values() for x in group if x["required"] and x["band"]==band]
            assert len(rows)==(200 if split=="train" else 40)
            values=[margins(x,witnesses[x["task_id"]]) for x in rows]
            assert min(values)>=0
            tally=Counter()
            for x in rows:
                m=counts(x)
                tally.update(n=1,only_one=int(m["feasible"]==1),forced_corridor=int(m["moves"]==1),
                             choice_but_only_one_safe=int(m["feasible"]==1 and m["moves"]>1),
                             no_safe_toward_goal=int(m["toward_feasible"]==0),
                             every_open_move_safe=int(m["moves"]==m["feasible"]))
            by_band[str(band)]=dict(counts=tally,margin_histogram=dict(sorted(Counter(values).items())),
                                     median_margin=median(values))
            print(split,band,dict(tally),min(values),median(values),max(values),flush=True)
        reports[split]=dict(sha=digest(path),bands=by_band)
    course.register(DEST/"margins.json",dict(code=digest(Path(__file__)),oracle=digest(OUT.parent/"service_pair_deadlines.py"),
                    witnesses=digest(OUT/"witnesses.json"),results=reports))


if __name__=="__main__":
    main()
