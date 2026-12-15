"""Independently verify the generator fuel invariant and its observable visit-history bound."""
from collections import Counter, deque
import json
import sys

from audit_fuel_gradient import Board, Trip, goal_dist
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put

sys.path.insert(0,str(SURVEY))
from first_refuel import no_prior_fuel


def direct(grid):
    w=len(grid[0]);flat="".join(grid);start=flat.index("A");goal=flat.index("B")
    seen={start};queue=deque([(start,0)])
    dirs=((-w,0,-w),(1,1,0),(w,0,w),(-1,-1,0),(1-w,1,-w),(1+w,1,w),(-1+w,-1,w),(-1-w,-1,-w))
    while queue:
        p,dist=queue.popleft()
        if p==goal:return dist
        for step,dx,dy in dirs:
            n=p+step
            if n in seen or flat[n]=="#" or flat[p+dx]=="#" or flat[p+dy]=="#":continue
            seen.add(n);queue.append((n,dist+1))
    raise ValueError("Unreachable exit")


def main():
    spatial=ROOT/"results/E-0016/sequence/spatial/large.jsonl";train=ROOT/"results/E-0016/data/train.jsonl"
    prior={}
    for source in (spatial,train):
        margins=[]
        for raw in source.read_bytes().splitlines():
            row=json.loads(raw);d=direct(row["grid"]);margins.append(d-row["fuel"])
            assert row["fuel"]<d and row["health"]<d
            if "direct" in row:assert row["direct"]==d
        prior[source.name+":"+source.parent.name]=dict(maps=len(margins),minimum_fuel_shortfall=min(margins),source=digest(source))
    states={r["index"]:r for r in json.loads((SURVEY/"budget-loss-audit.json").read_bytes())["states"]}
    raw=spatial.read_bytes().splitlines();counts=Counter();critical=[]
    for i in range(600):
        row=json.loads(raw[i]);b=Board(row);gb=goal_dist(b);trip=Trip(b)
        rec=json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())
        for t,a in enumerate(bytes.fromhex(rec["base"]["actions"])):
            trip.snapshot();w=b.width
            mem=tuple(bytes(trip.memory[j:j+w]).decode() for j in range(0,len(trip.memory),w))
            certified=no_prior_fuel(mem,(trip.p%w,trip.p//w),trip.f)
            original=trip.services["F"]==0
            assert not certified or original
            if original:assert gb[trip.p]>trip.f
            counts.update(physical_steps=1,before_first_F=int(original),certified_before_first_F=int(certified))
            if i in states and t==states[i]["step"]:
                spec=states[i]
                fleft,hleft,fd,rd,goal,possible_f,possible_r,optimistic=spec["per_move"][a]
                if certified and fleft!=100:assert goal>fleft
                needed=certified or optimistic>fleft
                critical.append(dict(index=i,before_first_F=original,certified=certified,optimistic_exit_over_budget=optimistic>fleft,
                                     true_f_interdiction=bool(needed and fd>fleft),public_f_interdiction=bool(needed and min(possible_f)>fleft),
                                     extra_true=bool(certified and optimistic<=fleft and fd>fleft),
                                     extra_public=bool(certified and optimistic<=fleft and min(possible_f)>fleft)))
            trip.step(a)
        assert trip.status==rec["base"]["outcome"]
    assert len(critical)==98
    summary={k:sum(r[k] for r in critical) for k in critical[0] if k!="index"}
    generator=ROOT/"results/ARC-dot/source/ARC-stress-100/make_hard_maps.py"
    out=dict(source_sets=prior,generator=digest(generator),episodes=600,counts=counts,
             critical_summary=summary,critical=critical,rule=digest(SURVEY/"first_refuel.py"))
    put(SURVEY/"first-refuel-audit.json",encode(out));print(prior,dict(counts),summary,flush=True)


if __name__=="__main__":
    main()
