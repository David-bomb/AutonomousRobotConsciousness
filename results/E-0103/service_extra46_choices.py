"""В какой момент решения о выборе ветви ещё допускают выигрыш на учебном банке сервисов?"""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch

from service_extra46 import OUT as RUNS,SOURCE,rows,BANK
from service_orbit46_replay import collect
from service_stuck_profile import degrees
from service_window_profile import observe
from train_policy_drift import network
from protocol import HERE,course,read,digest
from policy_impl import batch,encode

OUT=HERE/"extra46-choices"

def points(row,rec):
    env=course.CourseRide(row)
    forks=[]
    closest=[]
    seen=set()
    spotted=False
    result={}
    for i,c in enumerate(rec["commands"]):
        v=env.view()
        if v in seen:break
        seen.add(v)
        m=observe(v,int(c))
        spotted|=m["visible"]
        if not spotted and degrees(v)>=3:
            forks.append(i)
            d=min(x for x in (v.fuel_distance,v.repair_distance) if x is not None)
            closest.append((d,i))
        if m["choice"] and not m["center"]:
            result["near"]=i
            break
        assert env.step(int(c))[1]==(i+1==rec["steps"])
    if forks:
        result.update(first=forks[0],closest=min(closest)[1])
    return result

def field(row,rec,j):
    env=course.CourseRide(row)
    for c in rec["commands"][:j]:assert not env.step(int(c))[1]
    return encode(env.view())

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"train/result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(BANK/"train.json"),
        collector=digest(HERE/"service_orbit46_replay.py"),degree=digest(HERE/"service_stuck_profile.py"),baseline=digest(RUNS/"train/result.json"),
        design="Only the 1000 additional train parents. Before seeing any station, compare first public degree >=3 fork to fork with lowest of current reported public service distances. Separately check first immediate station choice. For every unique selected prefix try all eight real actions and full greedy native continuation. No witness files, route labels, private stocks or validation in training signals."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"train"/file
        assert digest(f)==h
        for t in read(f):original[t["ride"]["name"]]=t["ride"]
    bank=rows("train")
    assert len(bank)==len(original)==1000 and all("train" in row["name"] for row in bank)
    cases=[]
    where={}
    for row in bank:
        rec=original[row["name"]]
        profile=points(row,rec)
        tid=row["task_id"]
        where[tid]=profile
        for j in sorted(set(profile.values())):cases.append((row,j,rec))
    course.register(OUT/"positions.json",where)
    print("positions",len(cases),flush=True)
    net=network(actor)
    hashes={}
    total=Counter()
    groups=defaultdict(Counter)
    gains=defaultdict(set)
    features=[]
    rewards=[]
    flags=[]
    greedy=[]
    ids=[]
    for start in range(0,len(cases),12):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+12]
        if not path.exists():course.register(path,collect(net,part))
        records=read(path)
        hashes[path.name]=digest(path)
        assert len(records)==len(part)
        for row,pos,base in part:
            tid=row["task_id"]
            rec=records[tid+"-"+str(pos)]
            tapes=rec["rides"]
            assert len(tapes)==8 and rec["step"]==pos and tapes[rec["greedy"]]==base
            wins=sum(t["success"] for t in tapes)
            extra=int(not base["success"] and wins>0)
            total.update(states=1,episodes=8,commands=sum(r["steps"] for r in tapes),shared_prefix_commands=pos*8,
                         baseline=base["success"],accessible=int(wins>0),wins=wins,new=extra)
            marks=[]
            for kind in ("first","closest","near"):
                match=where[tid].get(kind)==pos
                marks.append(match)
                if not match:continue
                for key in (kind,kind+("-skip" if row["family"]=="svc1-skip" else "-mandatory")):
                    if extra:gains[key].add(tid)
                    groups[key].update(maps=1,baseline=base["success"],accessible=int(wins>0),wins=wins,new=extra)
            features.append(field(row,base,pos))
            flags.append(marks)
            ids.append(tid)
            rewards.append([t["actual_return"] for t in tapes])
            greedy.append(rec["greedy"])
        if start%240==0:print(start,dict(total),flush=True)
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    q=torch.cat([net(*batch(features[j:j+32],"cpu")) for j in range(0,len(features),32)])
    hook.remove()
    assert q.argmax(1).tolist()==greedy
    path=OUT/"data.npz"
    if not path.exists():
        tmp=path.with_suffix(".tmp.npz")
        np.savez(tmp,head=torch.cat(captured).numpy(),q=q.numpy(),r=np.array(rewards,np.float32),flags=flags,tasks=ids)
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as t:assert np.array_equal(t["tasks"],ids) and np.array_equal(t["q"],q.numpy())
    overlap={suffix:len(gains["first"+suffix]&gains["closest"+suffix]) for suffix in ("","-mandatory","-skip")}
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),total=total,files=hashes,locations=digest(OUT/"positions.json"),
                                          groups=groups,overlap=overlap,data=digest(path)))
    print(dict(total),dict(groups),overlap,flush=True)

if __name__=="__main__":main()
