"""После выхода из тупика найти первую наблюдаемую развилку и фактическую команду."""
from collections import Counter
from pathlib import Path
import sys
from service_stuck_profile import degrees
from service_followup_report import OUT as TRIALS
from frontier_data import FOLDER
from policy_impl import MOVES
from protocol import HERE,course,read,digest
from maze.grid import destination

OUT=HERE/"leaf-return"


def analyze(row,tape):
    env=course.CourseRide(row)
    trace=[]
    cache={}
    pos=[]
    for i,c in enumerate(tape):
        v=env.view()
        if v not in cache:cache[v]=degrees(v)
        pos.append(v.position)
        done=env.step(int(c))[1]
        assert done==(i+1==len(tape))
        moved=env.view().moved
        trace.append((cache[v],moved,v.window[1][1]))
    pos.append(env.view().position)
    events=[]
    seen=set()
    for i,(degree,moved,symbol) in enumerate(trace):
        if not i or not moved or degree!=1 or pos[i] in seen:continue
        seen.add(pos[i])
        step=dict(exit=i,service=symbol in "FR",returned=pos[i] in pos[i+2:],immediate=pos[i]==pos[i+2] if i+2<len(pos) else False)
        passed=set()
        prior=pos[i]
        for j in range(i+1,len(tape)):
            d,advanced,cell=trace[j]
            if pos[j] in seen:break
            if d>=3:
                step.update(fork=j,fork_degree=d,fork_service=cell in "FR",back=(pos[j+1]==prior),bump=not advanced,
                    revisit=advanced and pos[j+1] in passed,visited=advanced and pos[j+1] in pos[:i],
                    prev_seen=pos[j] in pos[:i])
                break
            if advanced:
                passed.add(pos[j])
                prior=pos[j]
            if j>i+len(row["grid"])*len(row["grid"][0]):break
        events.append(step)
    return env.record(),events


def main():
    key=sys.argv[1]
    bank=read(FOLDER/"train.json")["native"]
    assert len(bank)==960 and all("train" in x["name"] for x in bank)
    tasks={x["task_id"]:x for x in bank}
    if key=="raw":
        src=HERE/"turn-decisions/result.json"
        tids=list(read(HERE/"service-diagonal/traces.json"))
        tapes={t:read(src.parent/"cases"/(t+".json"))["commands"] for t in tids}
        assert len(tapes)==655
    else:
        assert key in ("leaves-0","leaves-4","leaves-16","leaves-prep-top")
        src=TRIALS/key/"result.json"
        cases={}
        for file,h in read(src)["files"].items():
            assert digest(src.parent/file)==h
            for z in read(src.parent/file):cases[z["name"]]=z
        tapes={t:cases[row["name"]]["commands"] for t,row in tasks.items()}
    course.register(OUT/key/"registration.json",dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
        source=digest(src),design="Native training only. From each distinct leaf with actual movement away from it, observe the first subsequent cell with >=3 allowed actions before returning to an exited leaf. Record actual behavior, count each distinct leaf once per map. Report first events separately."))
    total=Counter()
    first=Counter()
    detail={}
    for t,tape in tapes.items():
        rec,events=analyze(tasks[t],tape)
        if key=="raw":assert rec["success"]
        else:assert rec==cases[tasks[t]["name"]]
        total["maps"]+=1
        if not events:continue
        detail[t]=events
        for n,e in enumerate(events):
            for stats in ([total,first] if n==0 else [total]):
                stats.update(exits=1,won=rec["success"],returned=int(e["returned"]),immediate=int(e["immediate"]),at_service=int(e["service"]))
                if "fork" in e:
                    stats.update(fork=1,fork_win=rec["success"],fork_return=int(e["returned"]),step_sum=e["fork"]-e["exit"])
                    for name in ("fork_service","back","bump","visited","prev_seen","revisit"):stats[name]+=int(e[name])
    course.register(OUT/key/"result.json",dict(registration=digest(OUT/key/"registration.json"),first=first,total=total,details=detail))
    print(key,dict(total),dict(first),flush=True)


if __name__=="__main__":main()
