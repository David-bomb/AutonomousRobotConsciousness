"""Посмертный разбор 17 отложенных пар фазы 62. Разметка недоступна политике."""
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path

from protocol import course, digest, read
from maze.grid import destination, wave
from maze.interface import Move
from service_pair_diagnostic import OUT, banks


def oracle(row):
    # Независимый поиск в ширину. Сравнение запасов возможно при одинаковой фазе износа.
    ride=course.CourseRide(row)
    grid=tuple(row["grid"])
    end=ride.env.level.goal
    period=ride.env.health_period
    limit=ride.env.limit
    dist={p:d for p,d,_ in wave(grid,[end])}

    @lru_cache(None)
    def neighbors(p):
        return tuple(destination(grid,p,m) for m in Move)

    @lru_cache(1024)
    def length(pos,fuel,health,elapsed):
        if pos==end: return 0
        if min(fuel,health)<=0 or elapsed+dist[pos]>limit: return None
        queue=deque([(pos,fuel,health,elapsed)])
        seen=defaultdict(list)
        while queue:
            p,f,h,t=queue.popleft()
            if p==end: return t-elapsed
            if t+dist[p]>limit: continue
            frontier=seen[p,t%period]
            if any(F>=f and H>=h for F,H in frontier): continue
            frontier.append((f,h))
            for move in set(neighbors(p)):
                tile="." if move is None else grid[move[1]][move[0]]
                target=p if move is None else move
                remaining=100 if tile=="F" else f-1
                condition=100 if tile=="R" else h-int((t+1)%period==0)
                if target==end or min(remaining,condition)>0:
                    queue.append((target,remaining,condition,t+1))
        return None

    assert length(ride.env.position,ride.env.fuel,ride.env.health,0)==ride.shortest==row["feasible_length"]
    return length,dist


def classify(row,rec,check):
    length,dist=check
    sim=course.CourseRide(row)
    env=sim.env
    visits=[]
    trace=[(env.position,env.fuel,env.health,0)]
    for i,cmd in enumerate(rec["commands"],1):
        before=env.refuels,env.repairs
        _,done=sim.step(int(cmd))
        assert done==(i==len(rec["commands"]))
        trace.append((env.position,env.fuel,env.health,i))
        if before!=(env.refuels,env.repairs):
            visits.append((i,"F" if before[0]!=env.refuels else "R"))
    assert sim.record()==rec and bool(visits)==bool(rec["services"])
    result=dict(name=row["name"],status=rec["status"],visits=visits,steps=rec["steps"])
    if rec["success"]:
        assert visits and length(*trace[-1])==0
        return dict(result,category="finished")
    # Если финиш возможен после команды, то он был возможен и перед ней.
    lo,hi=0,len(trace)-1
    assert length(*trace[hi]) is None
    while hi-lo>1:
        mid=(lo+hi)//2
        if length(*trace[mid]) is None: hi=mid
        else: lo=mid
    previous=length(*trace[lo])
    assert previous is not None and length(*trace[hi]) is None
    p,q=trace[lo][0],trace[hi][0]
    kind=("blocked" if p==q else "closer" if dist[q]<dist[p] else "away" if dist[q]>dist[p] else "level")
    category=("never_visited" if not visits else "after_service" if visits[0][0]<hi else
              "on_service" if visits[0][0]==hi else "before_service")
    return dict(result,category=category,lost_at=hi,position=p,next_position=q,move=tuple(Move)[int(rec["commands"][lo])].name,
                previous_feasible=previous,goal_before=dist[p],goal_after=dist[q],kind=kind)


def main():
    data=banks()["probe"]
    checks={x["name"]:oracle(x) for rows in data.values() for x in rows}
    for path in sorted(OUT.glob("*/metrics.json")):
        m=read(path)
        result=dict(code=digest(Path(__file__)),metrics=digest(path))
        for kind,rows in data.items():
            src=m["probe-"+kind]
            tape=OUT.parents[1]/src["tape"]
            assert digest(tape)==src["sha"]
            details=[classify(x,rec,checks[x["name"]]) for x,rec in zip(rows,read(tape),strict=True)]
            result[kind]=dict(counts=Counter(x["category"] for x in details),
                              loss_move=Counter(x["kind"] for x in details if "kind" in x),items=details)
        course.register(path.parent/"deadlines.json",result)
        print(path.parent.name,dict(result["hard"]["counts"]),dict(result["hard"]["loss_move"]),flush=True)


if __name__=="__main__":
    main()
