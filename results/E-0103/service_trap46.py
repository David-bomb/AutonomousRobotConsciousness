"""Восемь реальных продолжений на развилках до и после тупика."""
from collections import Counter
from pathlib import Path
import torch

from service_entry46 import OUT as RUNS,SOURCE
from service_cycle44 import collect
from service_stuck_profile import degrees
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE,course,read,digest

OUT=HERE/"trap46"

def positions(row,tape):
    env=course.CourseRide(row)
    forks=[]
    seen=set()
    end=None
    before=after=None
    for i,c in enumerate(tape["commands"]):
        v=env.view()
        if v in seen:break
        seen.add(v)
        d=degrees(v)
        if end is None and v.moved and d==1:
            end=i
            if forks:before=forks[-1]
        if d>=3:
            if end is not None:
                after=i
                break
            forks.append(i)
        assert env.step(int(c))[1]==(i+1==tape["steps"])
    return None if end is None else dict(end=end,before=before,after=after)

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        collector=digest(HERE/"service_cycle44.py"),degree=digest(HERE/"service_stuck_profile.py"),baseline=digest(RUNS/"native/result.json"),
        design="Take last observed degree >=3 before first actual arrival in a dead end, first such fork after it, native train only. No forced moves in policy. Evaluate all eight commands followed by the same frozen policy 46 on train only. No added agent inputs. Include all outcomes, check baseline."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    cases=[]
    where={}
    for row in rows:
        rec=original[row["name"]]
        profile=positions(row,rec)
        if not profile:continue
        tid=row["task_id"]
        where[tid]=profile
        for kind in ("before","after"):
            if profile[kind] is not None:cases.append((tid,row,rec,profile[kind]))
    assert len(where)==353
    course.register(OUT/"positions.json",where)
    print("tasks",len(where),"forks",len(cases),flush=True)
    net=network(actor)
    hashes={}
    total=Counter()
    groups={k:Counter() for k in ("before","after")}
    gains={k:set() for k in groups}
    for start in range(0,len(cases),12):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+12]
        if not path.exists():course.register(path,{x["task"]+"-"+str(x["step"]):x for x in collect(net,part)})
        records=read(path)
        hashes[path.name]=digest(path)
        assert len(records)==len(part)
        for tid,row,base,pos in part:
            rec=records[tid+"-"+str(pos)]
            tapes=rec["rides"]
            assert len(tapes)==8 and rec["step"]==pos and tapes[rec["greedy"]]==base
            wins=sum(t["success"] for t in tapes)
            kind="before" if where[tid]["before"]==pos else "after"
            if wins and not base["success"]:gains[kind].add(tid)
            groups[kind].update(maps=1,baseline=base["success"],accessible=int(wins>0),wins=wins,new=int(not base["success"] and wins>0))
            total.update(forks=1,episodes=8,commands=sum(r["steps"] for r in tapes),shared_prefix_commands=pos*8,
                baseline=base["success"],accessible=int(wins>0),new=int(not base["success"] and wins>0),wins=wins,
                first_move=int(pos==0),rescue_late=int(pos>0 and not base["success"] and wins>0))
        if start%120==0:print(start,len(cases),dict(total),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),total=total,files=hashes,locations=digest(OUT/"positions.json"),groups=groups,intersection=len(gains["before"]&gains["after"]),union=len(gains["before"]|gains["after"])))
    print(dict(total),groups,len(gains["before"]|gains["after"]),flush=True)

if __name__=="__main__":main()
