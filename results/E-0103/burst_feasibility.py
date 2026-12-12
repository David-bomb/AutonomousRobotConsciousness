"""После поездок определить, оставался ли физически возможен финиш в момент вмешательства."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median

from burst_probe import OUT
from frontier_data import FOLDER
from one_move_probe import OUT as SINGLE
from protocol import HERE, SEED, course, digest, read
from maze.interface import Move


def even_phase(env):
    if env.status.name!="RUNNING":
        return 0 if env.status.name=="SUCCESS" else None
    assert env.steps%env.health_period==0
    level=replace(env.level,start=env.position,fuel=env.fuel,health=env.health)
    return course.shortest_finish(level,env.limit-env.steps,env.health_period)


def possible(row,prefix):
    ride=course.CourseRide(row)
    for action in prefix:
        ride.step(int(action))
    env=ride.env
    if env.status.name!="RUNNING" or env.steps%env.health_period==0:
        return even_phase(env)
    assert env.health_period==2
    # One native step advances the phase to zero. Use fresh environments so
    # branch memory and the state of the main native trajectory never interact.
    lengths=[]
    for index,_ in enumerate(Move):
        trial=course.CourseRide(row)
        for action in prefix:
            trial.step(int(action))
        trial.step(index)
        length=even_phase(trial.env)
        if length is not None:
            lengths.append(1+length)
    return min(lengths,default=None)


def main():
    cases=read(OUT/"result.json")["by_case"]
    source=HERE/"baselines"/f"grpo-{SEED}"/"parent-train/rides.json"
    original={r["name"]:r for r in read(source)}
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    counts=Counter()
    details={}
    for tid,variants in cases.items():
        row=rows[tid]
        record=original[row["name"]]
        moves=record["commands"]
        shifts=read(SINGLE/"records"/(tid+".json"))["triggers"]
        trigger=read(OUT/"records"/(tid+".json"))["trigger"]
        assert trigger==min((t for k,t in shifts.items() if k!="start"),default=0)
        cache={}
        def distance(t):
            if t not in cache:
                cache[t]=possible(row,moves[:t])
            return cache[t]
        lo,hi=0,len(moves)
        assert distance(lo)==row["feasible_length"] and distance(hi) is None
        while hi-lo>1:
            mid=(hi+lo)//2
            if distance(mid) is None:
                hi=mid
            else:
                lo=mid
        d=distance(trigger)
        assert (d is not None)==(trigger<hi)
        if any(variants.values()):
            assert d is not None
        counts.update(n=1,feasible_at_trigger=int(d is not None),already_lost=int(d is None),
            lost_first_command=int(hi==1),lost_within_five=int(hi<=5),trigger_initial_fallback=int(len(shifts)==1),
            feasible_but_no_sample_won=int(d is not None and not any(variants.values())))
        details[tid]=dict(trigger=trigger,first_irrecoverable=hi,steps=len(moves),at_trigger=d,
                          previous_remaining=distance(hi-1),terminal=record["status"],sampled=variants)
    result=dict(counts=counts,median_first_irrecoverable=median(r["first_irrecoverable"] for r in details.values()),
                median_ride_steps=median(r["steps"] for r in details.values()),details=details,script=digest(Path(__file__)),
                data=digest(OUT/"result.json"),train=digest(FOLDER/"train.json"),greedy=digest(source),
                use="Retrospective diagnosis only. Event times, feasible actions, stocks and remaining distance are not training inputs or navigation decisions.")
    course.register(OUT/"physical-feasibility.json",result)
    print(dict(counts),"median first unrecoverable command",result["median_first_irrecoverable"],"median ride",result["median_ride_steps"],flush=True)


if __name__=="__main__":
    main()
