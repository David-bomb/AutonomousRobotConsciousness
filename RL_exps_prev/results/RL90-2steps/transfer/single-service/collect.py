"""Counterfactual action and full-option rides from the first actual service."""
import argparse
import json
import random
from collections import Counter
from shared import HERE,MOVES,Status,np,pair,rows,make_env,wave,legal,clone,encode,truth_kind,stage

def play(row,existing,branching):
    env=make_env(row)
    hist=(None,None)
    decision={}
    marks=[]
    actions=[]
    first=None
    second=None
    initial=None
    ids=[int(z) for z in existing["actions"]] if existing else []
    def own(v,h):
        key=v,h
        if key not in decision:
            decision[key]=int(wave().scores(v,h).argmax())
        return decision[key]
    while env.status is Status.RUNNING:
        v=env.view
        k=truth_kind(env)
        if k and first is None:
            first=dict(kind=k,step=env.steps,position=v.position,fuel=v.fuel,health=v.health,
                       df=v.fuel_distance,dr=v.repair_distance)
            initial=(clone(env),hist)
        if env.refuels and env.repairs and second is None:
            second=env.steps
        a=ids[env.steps] if existing else own(v,hist)
        decision[v,hist]=a
        if branching and k and stage(v)==k and legal(v).sum()>=2:
            marks.append((clone(env),hist,a))
        env.step(MOVES[a]);actions.append(a);hist=pair(v)
    baseline=encode(env,actions)
    if existing:
        assert baseline["actions"]==existing["actions"] and baseline["status"]==existing["outcome"]
    rec=dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],baseline=baseline,first=first,
             second=second,branches=[],options={})
    if not branching or initial is None:
        return rec
    rng=random.Random(int(row["geometry"][:12],16))
    fail=baseline["status"]!="SUCCESS"
    if not fail and rng.random()>.47:
        return rec
    def priority(t):
        e,h,a=t;v=e.view
        return rng.random()+.67*(legal(v).sum()>=3)+.17*(v.fuel-v.fuel_distance<=3)
    if marks:
        earliest=marks[0]
        marks=[earliest]+sorted(marks[1:],key=priority,reverse=True)[:(12 if fail else 3)]
    def finish(e,h,first_a=None,expert=None):
        acts=[];second_step=None
        while e.status is Status.RUNNING:
            v=e.view
            if e.refuels and e.repairs and second_step is None:
                second_step=e.steps
            a=first_a if not acts and first_a is not None else own(v,h)
            if expert and stage(v)==first["kind"] and (not acts or first_a is None):
                from options import select
                a=select(expert,v,h,a)
            e.step(MOVES[a]);acts.append(a);h=pair(v)
        result=encode(e,acts);result["second"]=second_step
        return result
    for e,h,a0 in marks:
        outcomes={}
        for a in np.flatnonzero(legal(e.view)):
            if a==a0:
                outcome=dict(baseline,actions=baseline["actions"][e.steps:],second=second)
            else:
                outcome=finish(clone(e),h,int(a))
            outcomes[str(a)]=outcome
        rec["branches"].append(dict(step=e.steps,own=a0,outcomes=outcomes))
    return rec

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("bank",choices=["fit","pick","large","seq"])
    ap.add_argument("output")
    ap.add_argument("n",type=int)
    ap.add_argument("--offset",type=int,default=0)
    ap.add_argument("--baseline-only",action="store_true")
    args=ap.parse_args()
    bank,ledgers=rows(args.bank)
    path=HERE/args.output
    done={json.loads(l)["geometry"] for l in path.read_bytes().splitlines()} if path.exists() else set()
    with path.open("a",encoding="utf8") as out:
        for r in bank[args.offset:args.offset+args.n]:
            if r["geometry"] in done:
                continue
            result=play(r,ledgers.get(r["geometry"]),not args.baseline_only)
            out.write(json.dumps(result,separators=(",",":"))+"\n");out.flush();done.add(r["geometry"])
            if len(done)%20==0:print("maps",len(done),flush=True)
