"""Independent schedule, pooled updates, historical state and budget audit."""
from collections import Counter
import json
from pathlib import Path
import random
from archive108 import *
from core108 import engine,pinned,registered,config,MAN,MARK,ARCH,bind,fingerprint,SEED

def block(e,queue,rng,groups,rows,step,physical):
    check(0<len(rows)<=16,"Block size")
    paths=[]
    advantages=[]
    counts=Counter()
    for r in rows:
        task,kind=queue.next()
        check((task,kind,queue.i)==(r["task"],r["kind"],r["group"]),"Unexpected draw")
        check(r["accepted"] and len(r["rides"])==4,"Group width")
        check(sum(v["success"] for v in r["rides"])==r["wins"],"Wins")
        if r["wins"]<4:queue.weak.add(task)
        rewards=[v["actual_return"] for v in r["rides"]]
        check((min(rewards)!=max(rewards))==r["varying"],"Group dispersion")
        advantages.extend(e.obj.advantages(rewards,"grpo",task,{}))
        counts[kind]+=1
        counts["varying"]+=r["varying"]
        counts["wins"]+=r["wins"]
        for ride in r["rides"]:
            check(ride["name"]==e.rows[task]["name"] and len(ride["commands"])==ride["steps"],"Map/length")
            step+=ride["steps"]
            paths.append(range(ride["steps"]))
            if physical:
                env=e.course.CourseRide(e.rows[task])
                for j,a in enumerate(ride["commands"],1):
                    check(bool(env.step(int(a))[1])==(j==ride["steps"]),"Termination")
                check(env.record()==ride,"Physics")
        last=r is rows[-1]
        check(r["commands"]==step and r["updates"]==2*(groups+len(rows) if last else groups),"Accounting")
        check((r["mean_loss"] is not None)==last,"Loss should be at block end only")
    for _ in range(2):
        for batch in e.partition(paths,rng,len(rows)):
            counts["flat_batches"]+=int(not any(advantages[i]!=0 for i,t in batch))
    return counts,step

def timeline(e,tag,physical):
    root=BR[tag]
    q=e.schedule(e.pools,SEED)
    rng=random.Random(SEED+1)
    old=MAN["runs"][tag]["snapshots"]
    lines=pinned(root/"groups.jsonl").read_bytes().splitlines(keepends=True)
    tape=[json.loads(line) for line in lines]
    records={}
    state_checks={}
    g,c=0,0
    totals=Counter()
    batches=0
    for b in sorted(map(int,old)):
        q.begin_block(config(tag,"archive",b))
        t=old[str(b)]
        block_sizes=[]
        while c<b:
            rows=[]
            for row in tape[g:g+16]:
                rows.append(row)
                if row["commands"]>=b:break
            stats,c=block(e,q,rng,g,rows,c,physical and b<=131072)
            g+=len(rows)
            block_sizes.append(len(rows))
            totals.update(stats)
            batches+=1
        check((c,g,2*g)==(t["commands"],t["groups"],t["updates"]),"Budget endpoint")
        check(sha(b"".join(lines[:g]))==t["prefix"],"Prefix")
        records[b]=dict(blocks=batches,block_sizes=block_sizes,commands=c,updates=2*g,groups=g,counts=dict(totals),
                        physical=bool(physical and b<=131072),queue=fingerprint(normalize(q)),permutation_rng=fingerprint(rng.getstate()))
        if t["state"]:
            state=old_state(pinned(D/t["state"]["file"]))
            fields=dict(queue=normalize(q)==normalize(state["schedule"]),shuffle=rng.getstate()==state["rng"],
                        groups=q.i==state["groups"],updates=2*g==state["updates"],history=state["history"]=={})
            state_checks[b]=fields
        print(tag,b,g,c,2*g,block_sizes[-1],state_checks.get(b),flush=True)
    return dict(records=records,available=state_checks)

def main():
    check(verify()["archive"]==ARCH,"Archive")
    e=engine(False)
    check(read(DATA/"decisions/uniform-diagnostic.json")=={"eligible":[]} and
          read(N/"registration.json")["online"]["budgets"]==STEPS["R28"] and
          read(Q/"registration.json")["first_cumulative_updates"]==[12288,16384],"Registration")
    checks={}
    for tag in BR:
        t=timeline(e,tag,True)
        checks[tag]=t
    for t in checks.values():
        for fields in t["available"].values():check(all(fields.values()),str(fields))
    result=dict(script=digest(Path(__file__)),core=digest(I/"core108.py"),manifest=MARK,verified=checks,
         source_hashes=MAN["code"],note="Independent draw reconstruction and command replay through initial online budgets. No legacy optimizer restored.")
    bind(I/"history.json",result)
if __name__=="__main__":main()
