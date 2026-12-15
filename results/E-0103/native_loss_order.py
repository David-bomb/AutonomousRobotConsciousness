"""В какой момент повтор одного BlindView ещё можно было прервать? Только разбор записанных поездок."""
from collections import Counter
import gc
from pathlib import Path
from statistics import median

from protocol import DEV, HERE, course, digest, read
from service_pair_deadlines import oracle
from maze.grid import destination
from maze.interface import Move

OUT=HERE/"native-loss-order"
SOURCE=HERE/"leader39-own-choices"
LEADER=HERE/read(HERE/"service-stage/design.json")["donors"]["side39"]
TRAIN=HERE/"service-skills-v1/train-pools.json"


def audit(row,t):
    sim=course.CourseRide(row)
    e=sim.env
    assert row["name"]==t["name"] and sim.shortest==t["shortest"]
    states=[]
    seen={}
    visits=[]
    repeat=None
    for i,c in enumerate(t["commands"]):
        states.append((e.position,e.fuel,e.health,e.steps))
        view=sim.view()
        if view in seen:
            first,prev=seen[view]
            assert prev==c
            if repeat is None:
                repeat=i
                length=i-first
        else:
            seen[view]=(i,c)
        prev=(e.refuels,e.repairs)
        _,done=sim.step(int(c))
        if (e.refuels,e.repairs)!=prev: visits.append((i+1,"F" if prev[0]!=e.refuels else "R"))
        assert done==(i+1==t["steps"])
    states.append((e.position,e.fuel,e.health,e.steps))
    assert sim.record()==t
    record=dict(name=row["name"],status=t["status"],commands=t["steps"],bumps=t["bumps"],
                services=t["services"],shortest=t["shortest"],success=t["success"],first_repeat_after=repeat)
    if t["success"]:
        assert repeat is None
        return record
    # При точном повторе известна неизменная петля. Проверяем, в какой момент ещё оставалось время.
    reachable,d=oracle(dict(row,feasible_length=t["shortest"]))
    lo,hi=0,t["steps"]
    assert reachable(*states[hi]) is None
    while hi-lo>1:
        mid=(lo+hi)//2
        if reachable(*states[mid]) is not None: lo=mid
        else: hi=mid
    assert reachable(*states[lo]) is not None and reachable(*states[hi]) is None
    if repeat is None: kind="no_repeat"
    elif repeat<hi: kind="repeat_before_loss"
    elif repeat==hi: kind="repeat_at_loss"
    else: kind="repeat_after_loss"
    a,f,h,_=states[lo]
    b=states[hi][0]
    cmd=tuple(Move)[int(t["commands"][lo])]
    assert (destination(row["grid"],a,cmd) or a)==b
    distance="bump" if a==b else ("closer" if d[b]<d[a] else "further" if d[b]>d[a] else "same")
    # Считаем только открытые направления. Ударом нельзя улучшить доступность финиша.
    safe=[]
    for move in Move:
        target=destination(row["grid"],a,move)
        if target is None: continue
        tile=row["grid"][target[1]][target[0]]
        fuel=100 if tile=="F" else f-1
        health=100 if tile=="R" else h-int(hi%e.health_period==0)
        if reachable(target,fuel,health,hi) is not None:
            safe.append((move.name,d[target]-d[a],tile))
    assert safe and cmd.name not in {x[0] for x in safe}
    return dict(record,lost_at=hi,order=kind,period=length if repeat is not None else None,
                had_service=any(i<hi for i,_ in visits),loss_move=cmd.name,loss_distance=distance,
                choices=len(safe),closer_possible=any(x[1]<0 for x in safe),
                service_forced=all(x[2] in "FR" for x in safe),
                reversal=bool(lo and states[lo-1][0]==b and a!=b),position=a)


def summarize(rows):
    failed=[x for x in rows if not x["success"]]
    return dict(n=len(rows),finished=len(rows)-len(failed),commands=sum(x["commands"] for x in rows),
                median_lost=median(x["lost_at"] for x in failed),lost_first3=sum(x["lost_at"]<=3 for x in failed),
                **{k:Counter(str(x[k]) for x in failed) for k in ("order","status","period","loss_distance","had_service","closer_possible","service_forced","choices","reversal")})


def main():
    file=SOURCE/"result.json"
    assert digest(file)==read(HERE/"route39-free/registration.json")["original"]
    assert digest(LEADER/"weights.pt")==read(SOURCE/"registration.json")["weights"]
    assert digest(TRAIN)==read(HERE/"service-skills-v1/registration.json")["files"]["service-skills-v1/train-pools.json"]
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    source=read(file)["cases"]
    def orig(x):
        tid=x["task_id"]
        path=SOURCE/"cases"/(tid+".json")
        assert digest(path)==source[tid]
        return read(path)["base"]
    def emit(split,pairs,n,wins):
        records=[]
        for i,(row,t) in enumerate(pairs):
            path=OUT/split/(row["name"]+".json")
            if not path.exists(): course.register(path,audit(row,t))
            records.append(read(path))
            if i%10==0: gc.collect()
            if i%100==99: print(split,i+1,flush=True)
        s=summarize(records)
        assert s["n"]==n and s["finished"]==wins and len(set(x["name"] for x in records))==n
        course.register(OUT/(split+".json"),s)
        print(split,s,flush=True)
    tape=LEADER/"dev/rides.json"
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),reachability=digest(HERE/"service_pair_deadlines.py"),
        dev=digest(DEV),train=digest(TRAIN),dev_tape=digest(tape),train_tapes=digest(file),actor=digest(LEADER/"weights.pt"),
        policy="Only measurement. First exact BlindView repeat after t commands, loss on command k. A different choice at the repeat can still finish iff t<k. No new rollouts."))
    dev={x["name"]:course.enriched(x) for x in course.assess_rows("dev")}
    emit("dev",((dev[t["name"]],t) for t in read(tape)),100,39)
    emit("train",((x,orig(x)) for x in read(TRAIN)["native"]),960,301)


if __name__=="__main__":
    main()
