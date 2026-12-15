"""Восемь реальных продолжений на первых видимых развилках для 46."""
from collections import Counter
from pathlib import Path
import torch

from service_entry46 import OUT as RUNS,SOURCE
from service_cycle44 import collect
from service_stuck_profile import degrees
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE,course,read,digest

OUT=HERE/"fork46"

def fork(row,tape):
    env=course.CourseRide(row)
    seen=set()
    for i,c in enumerate(tape["commands"]):
        v=env.view()
        if v in seen:break
        seen.add(v)
        if degrees(v)>=3:return i
        assert env.step(int(c))[1]==(i+1==tape["steps"])
    return None

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        collector=digest(HERE/"service_cycle44.py"),degree=digest(HERE/"service_stuck_profile.py"),baseline=digest(RUNS/"native/result.json"),
        design="First observed degree >=3. Evaluate all eight commands followed by the same frozen policy 46 on train only. No added agent inputs. Include all outcomes, check baseline."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    cases=[]
    for row in rows:
        rec=original[row["name"]]
        pos=fork(row,rec)
        if pos is not None:cases.append((row["task_id"],row,rec,pos))
    net=network(actor)
    hashes={}
    total=Counter()
    for start in range(0,len(cases),12):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+12]
        if not path.exists():course.register(path,{x["task"]:x for x in collect(net,part)})
        records=read(path)
        hashes[path.name]=digest(path)
        assert len(records)==len(part)
        for tid,row,base,pos in part:
            rec=records[tid]
            tapes=rec["rides"]
            assert len(tapes)==8 and rec["step"]==pos and tapes[rec["greedy"]]==base
            wins=sum(t["success"] for t in tapes)
            total.update(maps=1,episodes=8,commands=sum(r["steps"] for r in tapes),shared_prefix_commands=pos*8,
                baseline=base["success"],accessible=int(wins>0),new=int(not base["success"] and wins>0),wins=wins,
                first_move=int(pos==0),rescue_late=int(pos>0 and not base["success"] and wins>0))
        if start%120==0:print(start,len(cases),dict(total),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),total=total,files=hashes))
    print(dict(total),flush=True)

if __name__=="__main__":main()
