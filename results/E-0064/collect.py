import argparse
from collections import Counter
from copy import copy
import time

from common import *
from switch import Policy


def clone(e):
    child=copy(e);child._memory=copy(e._memory)
    return child


def physical_signature(e):
    return (e.level,e.position,e.fuel,e.health,e.steps,e.refuels,e.repairs,e.status,
            e.last_move,e.moved,e.view,e._memory.grid,e.limit,e.health_period)


def constant(e,actor,moves):
    actions=[]
    while e.status is Status.RUNNING:
        a=actor(BlindView.observe(e.view));actions.append(str(MOVES.index(a)));e.step(a)
    return moves+"".join(actions)


def collect(m,row):
    table={};steps=0
    for lead in (2,3):
        e=environment(row);moves=constant(e,drivers(m)[lead],"")
        table[lead]=dict(**record(e,moves,row),program=lead,switch_at=None);steps+=len(moves)
    for lead in (0,1):
        e=environment(row);actor=drivers(m)[lead];seen={};actions=[]
        while e.status is Status.RUNNING:
            v=BlindView.observe(e.view);active=flags(v)
            for k,bit in enumerate(active):
                if bit and k not in seen:seen[k]=(clone(e),"".join(actions))
                if not bit and k in seen:raise ValueError((row["name"],"nonmonotone flag",k,e.steps))
            move=actor(v);actions.append(str(MOVES.index(move)));e.step(move)
        base=record(e,"".join(actions),row)
        table[lead]=dict(**base,program=lead,switch_at=None);steps+=len(actions)
        suffix={}
        for j,(first,tail,gate) in enumerate(PROGRAMS[4:],4):
            if first!=lead:continue
            if gate not in seen:
                table[j]=dict(**base,program=j,switch_at=None);continue
            record_env,prefix=seen[gate];t=record_env.steps;key=(tail,t)
            if key not in suffix:
                previous=physical_signature(record_env)
                alt=clone(record_env)
                assert physical_signature(alt)==previous and alt._memory is not record_env._memory
                moves=constant(alt,drivers(m)[tail],prefix)
                assert physical_signature(record_env)==previous
                suffix[key]=record(alt,moves,row);steps+=alt.steps-t
            table[j]=dict(**suffix[key],program=j,switch_at=t)
    return [table[j] for j in range(len(PROGRAMS))],steps


def lock(out):
    bank=read(admitted(BANK));panels={k:[] for k in ("fit","tune","held","rl","pilot","crosscheck")}
    assert len(bank)==12000
    families=sorted({r["family"] for r in bank});assert len(families)==10
    for family in families:
        ids=[i for i,r in enumerate(bank) if r["family"]==family];assert len(ids)==1200
        ids.sort(key=lambda i:hashlib.sha256(("64001/"+bank[i]["name"]).encode()).digest())
        panels["held"].extend(ids[:20]);panels["tune"].extend(ids[20:30]);panels["fit"].append(ids[30:190])
        panels["rl"].extend(ids[190:]);panels["pilot"].extend(ids[30:32]);panels["crosscheck"].append(ids[30])
    all_ids=panels["held"]+panels["tune"]+sum(panels["fit"],[])+panels["rl"]
    assert len(set(all_ids))==len(all_ids)==12000
    write(out/"split.json",panels);write(out/"result.json",dict(sha=sha(out/"split.json"),maps=len(bank)))


def maths(out):
    e=Environment(Level.parse("tiny\n20 20\nA....F...B"))
    v=BlindView.observe(e.view);assert flags(v)==(False,False,False)
    original=v.memory;c=clone(e);c.step(MOVES[1])
    assert e.view.memory==original and e.position!=(c.position) and e.steps==0 and c.steps==1 and e._memory is not c._memory
    m=initial();net=Policy(m);x=static_features(v);program=net.program_for(v)
    old=(False,)*3;trigger=[None]*3
    while e.status is Status.RUNNING:
        v=BlindView.observe(e.view);f=flags(v)
        assert all(not a or b for a,b in zip(old,f)) and np.array_equal(x,static_features(v)) and net.program_for(v)==program
        for k,b in enumerate(f):
            if b and trigger[k] is None:trigger[k]=e.steps
        old=f;e.step(MOVES[1])
    assert all(t is not None for t in trigger)
    s=Environment(Level.parse("unvisited\n5 5\nAFB"));assert flags(BlindView.observe(s.view))[1] is False
    s=Environment(Level.parse("covered\n5 5\nAF\n.B"))
    assert flags(BlindView.observe(s.view))[1] and s.refuels==0
    s=Environment(Level.parse("diagonal\n5 5\nA#\n#B"))
    assert not flags(BlindView.observe(s.view))[2] and not flags(BlindView.observe(s.view))[1]
    assert net.program_for(BlindView.observe(s.view))==0
    for j in range(16):
        ids=[expert_index(j,(False,)*3),expert_index(j,(True,)*3)]
        assert ids==list(PROGRAMS[j][:2])
    write(out/"result.json",dict(programs=PROGRAMS,trigger=trigger,clone_independent=True))


def sanity(out,m):
    bank=read(admitted(DEV));archives=[{q["name"]:q for q in read(admitted(path))} for path in REFERENCES]
    total=Counter()
    for row in bank:
        for j in range(4):
            ref=archives[j][row["name"]];r,_=run_program(m,row,j)
            if "refuels" not in ref or "repairs" not in ref:
                native_env=environment(row)
                for a in ref["moves"]:native_env.step(MOVES[int(a)])
                ref=dict(ref,refuels=native_env.refuels,repairs=native_env.repairs)
            for k in ("moves","steps","status","refuels","repairs"):
                if r[k]!=ref[k]:raise ValueError((row["name"],j,k))
            if j==0:
                e=environment(row);policy=Policy(m);only=[]
                while e.status is Status.RUNNING:
                    mv=policy(BlindView.observe(e.view));only.append(str(MOVES.index(mv)));e.step(mv)
                if "".join(only)!=r["moves"]:raise ValueError("untrained selector")
            append(out/"episodes.jsonl",r);total[j]+=r["success"]
    write(out/"result.json",dict(scores=total,streams=len(bank)*4))


def collect_stage(m,out,pilot,shard,extended=False):
    bank=read(admitted(BANK));spl=split()
    if pilot:ids=spl["pilot"]
    else:
        n=json.loads((RUN/"K01p/budget.json").read_text(encoding="utf-8"))["fit"]
        if extended:
            if n!=0:raise ValueError("extended budget only applies to the recorded pilot overrun")
            n=400
        if not n:raise ValueError("pilot exceeded the duration envelope")
        pilot_set=set(spl["pilot"])
        ids=[i for group in spl["fit"] for i in group[:n//10] if i not in pilot_set]+spl["tune"]+spl["held"]
        ids=ids[shard::2]
    write(out/"indices.json",ids)
    start=time.perf_counter();steps=0
    for i in ids:
        row=bank[i];v=BlindView.observe(environment(row).view)
        table,count=collect(m,row);steps+=count
        if pilot and i in spl["crosscheck"]:
            for j in range(16):
                actual,_=run_program(m,row,j)
                if actual!=table[j]:raise ValueError(("checkpoint reuse",i,j))
                append(out/"from-start.jsonl",actual)
        append(out/"maps.jsonl",dict(index=i,name=row["name"],family=row["family"],
                                     x=static_features(v).tolist(),programs=table,native_steps=count))
    seconds=time.perf_counter()-start
    write(out/"result.json",dict(maps=len(ids),programs=16,native_shared_steps=steps,seconds=seconds))
    if pilot:
        fit=next((n for n in (1600,800,400) if (n+280)*1.4*seconds/len(ids)/2<=2400),0)
        write(out/"budget.json",dict(fit=fit,elapsed=seconds,per_map=seconds/len(ids),
                                   estimate=(fit+280)*1.4*seconds/len(ids)/2))


def main():
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("K-LOCK","K-MATH","K00","K00r","K01p","K01t","K01t-b"))
    p.add_argument("--shard",type=int,choices=(0,1));a=p.parse_args()
    if (a.tag in ("K01t","K01t-b"))!=(a.shard is not None):p.error("--shard is required for a collection shard")
    out=output(a.tag+(f"-{a.shard}" if a.shard is not None else ""));torch.set_num_threads(1)
    if a.tag=="K-LOCK":lock(out);return
    if a.tag=="K-MATH":maths(out);return
    m=initial()
    if a.tag in ("K00","K00r"):sanity(out,m)
    else:collect_stage(m,out,a.tag=="K01p",a.shard,a.tag=="K01t-b")


if __name__=="__main__":main()
