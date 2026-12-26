"""Обновить реальные первые решения у станций для текущей сети 46."""
from collections import Counter
from pathlib import Path
import torch

from service_reverse46_data import SOURCE
from service_window_trial import collect
from service_window_profile import observe
from train_policy_drift import network
from retry_candidates import rides
from frontier_data import FOLDER
from protocol import HERE, SEED,course,read,digest
from policy_impl import MOVES

OUT=HERE/"entry46"

def first(row,tape):
    env=course.CourseRide(row)
    seen=set()
    for i,c in enumerate(tape["commands"]):
        v=env.view()
        if v in seen:break
        seen.add(v)
        status=observe(v,int(c))
        if status["choice"] and not status["center"]:return i
        assert env.step(int(c))[1]==(i+1==len(tape["commands"]))
    return None

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        collector=digest(HERE/"service_window_trial.py"),observer=digest(HERE/"service_window_profile.py"),baseline=digest(HERE/"retry_candidates.py"),
        design="Repeat actual first service choice trials from phase 92, refreshing the 960 train actors to current 46. At first physical choice between an adjacent station and another exit try all eight commands and the exact greedy 46 suffix. Never modify evaluation."))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    net=network(actor)
    originals={}
    profile={}
    cases=[]
    stats=Counter()
    for i in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        part=rows[i:i+20]
        tape=OUT/"native"/f"{i:04d}.json"
        if not tape.exists():course.register(tape,rides(net,part,0.,SEED))
        originals[tape.name]=digest(tape)
        for row,t in zip(part,read(tape),strict=True):
            assert row["name"]==t["name"]
            tid=row["task_id"]
            j=first(row,t)
            profile[tid]=j
            if j is not None:cases.append((row,j,t))
            stats.update(n=1,success=t["success"],service=bool(t["services"]),eligible=j is not None,
                         no_choice_fail=j is None and not t["success"],commands=t["steps"])
        if i%200==0:print("greedy",i,dict(stats),flush=True)
    course.register(OUT/"native/result.json",dict(files=originals,positions=profile,total=stats,events=len(cases),registration=digest(OUT/"registration.json")))
    print("sites",len(cases),stats,flush=True)
    total=Counter()
    counts=Counter()
    hashes={}
    for start in range(0,len(cases),12):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+12]
        if not path.exists():course.register(path,collect(net,part))
        records=read(path)
        hashes[path.name]=digest(path)
        assert len(records)==len(part)
        for row,pos,base in part:
            rec=records[row["task_id"]]
            tapes=rec["rides"]
            assert len(tapes)==8 and rec["step"]==pos and tapes[rec["greedy"]]==base
            kinds=rec["actions"]
            current=kinds[rec["greedy"]]
            win=base["success"]
            key=current+"-"+str(win)
            counts[key]+=1
            switches={"service","other","wall"}
            for k in sorted(switches):
                options=[z for t,z in zip(kinds,tapes,strict=True) if t==k]
                if not options:continue
                if any(x["success"] for x in options):counts[key+"-to-"+k+"-win"]+=1
                if not all(x["success"] for x in options):counts[key+"-to-"+k+"-loss"]+=1
            total.update(maps=1,episodes=8,commands=sum(r["steps"] for r in tapes),shared_prefix_commands=pos*8,
                baseline=win,accessible=int(any(r["success"] for r in tapes)),
                new=int(not win and any(r["success"] for r in tapes)),wins=sum(r["success"] for r in tapes))
        if start%180==0:print(start,dict(total),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),native=digest(OUT/"native/result.json"),
        total=total,counts=counts,files=hashes))
    print(dict(total),dict(counts),flush=True)

if __name__=="__main__":main()
