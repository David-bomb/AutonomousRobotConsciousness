"""Сопоставить последовательные учебные ступени и отдельные отложенные геометрии у лидера 144."""
from collections import Counter,defaultdict
import torch
from pathlib import Path
from service_start48 import SOURCE
from service_extra46 import rows as extra,BANK
from protocol import HERE,course,digest,read,SEED
from service_leaf_training import policy
from retry_candidates import rides
from service_window_profile import observe
from service_stuck_profile import degrees
from policy_impl import MOVES

OUT=HERE/"grade48"

def rows(split):
    if split=="course":
        source=HERE/"train-pools.json"
        assert digest(source)==read(HERE/"registration.json")["train"]
        bank=read(source)
        data=[v for g in range(1,6)for v in bank[str(g)]]
    elif split=="stage":data=[r for r in course.bank("stage")if r["stage"]<=5]
    elif split in ("train","validation"):data=extra(split)
    else:raise ValueError(split)
    if split in ("train","course"):assert all("train" in r["name"]for r in data)
    return data

def breakdown(row,t):
    e=course.CourseRide(row)
    states=set()
    seen=near=offer=accept=first=None
    for j,c in enumerate(t["commands"]):
        v=e.view()
        if v not in states:
            states.add(v)
            d=observe(v,int(c))
            if d["visible"] and seen is None:seen=j
            if d["near"] and near is None:near=j
            if d["choice"] and not d["center"] and offer is None:offer=j
            if d["accept"] and accept is None:accept=j
            if first is None and degrees(v)>=3:
                m=MOVES[int(c)]
                prev=v.last_move
                action="start" if prev is None else "straight" if m==prev else "back" if tuple(-x for x in m.value)==prev.value else "side"
                ds=[k for k in (v.fuel_distance,v.repair_distance) if k is not None]
                first=dict(step=j,visible=seen is not None,move=action,cols=degrees(v),distance=min(ds)if ds else None)
        assert e.step(int(c))[1]==(j+1==t["steps"])
    assert e.record()==t
    assert t["success"]==(t["status"]=="SUCCESS") and t["shortest"] is not None
    return dict(view=seen,near=near,choice=offer,accept=accept,junction=first)

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(BANK/"checks.json")==read(BANK/"registration.json")["files"]["service-skills-v1/checks.json"]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),check=digest(BANK/"checks.json"),
        rollout=digest(HERE/"retry_candidates.py"),profile=digest(HERE/"service_window_profile.py"),degree=digest(HERE/"service_stuck_profile.py"),
        train=digest(HERE/"train-pools.json"),stage=digest(SOURCE/"stage/rides.json"),seed=SEED,
        design="Frozen CPU diagnostic only. First five phases of original curriculum train, matching stage validation from phase 144 and supplemental service train and validation in separate folders. No changes to agent. Count available turn, visible station, immediate choice and actual service. No actions, features or targets from evaluation used for training."))
    net=policy(actor,"cpu")
    banks={k:rows(k)for k in ("course","stage","train","validation")}
    assert [len(v) for v in banks.values()]==[700,90,1000,200]
    assert not {x["geometry"]for k in ("train","course")for x in banks[k]}&{x["geometry"]for k in ("stage","validation")for x in banks[k]}
    stage={p["name"]:p for p in read(SOURCE/"stage/rides.json")}
    total={}
    for split,bank in banks.items():
        by=defaultdict(Counter)
        hashes={}
        for start in range(0,len(bank),20):
            if (HERE/"verified-target.json").exists():return
            path=OUT/split/f"{start:04d}.json"
            part=bank[start:start+20]
            if not path.exists():
                result=[stage[row["name"]]for row in part] if split=="stage" else rides(net,part,0.,SEED)
                course.register(path,[dict(ride=t,sites=breakdown(row,t))for row,t in zip(part,result,strict=True)])
            hashes[path.name]=digest(path)
            for row,t in zip(part,read(path),strict=True):
                rec=t["ride"]
                assert row["name"]==rec["name"]
                z=t["sites"]
                fork=z["junction"]
                keys=["total",row["family"],"stage"+str(row["stage"])]
                if "band"in row:keys+=["depth"+str(row["band"])]
                keys+=["required-"+(row.get("required")or"none")]
                for k in keys:
                    by[k].update(maps=1,won=rec["success"],qualified=int(rec["qualified"]),steps=rec["steps"],
                        visible=int(z["view"]is not None),choice=int(z["choice"]is not None),offer=int(z["near"]is not None),
                        service=int(z["accept"]is not None),fork=int(fork is not None),
                        before_view=int(bool(fork and not fork["visible"])),straight=int(bool(fork and fork["move"]=="straight")),
                        turn=int(bool(fork and fork["move"]=="side")),back=int(bool(fork and fork["move"]=="back")),
                        hit=rec["bumps"],length=rec["shortest"])
                    by[k][rec["status"]]+=1
            if start%200==0:print(split,start,by["total"]["won"],flush=True)
        course.register(OUT/split/"result.json",dict(registration=digest(OUT/"registration.json"),total=by,files=hashes))
        total[split]=dict(data=digest(OUT/split/"result.json"),totals=by["total"])
        print(split,[(k,d["won"],d["maps"]) for k,d in by.items()if k.startswith(("stage","svc1-"))],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),parts=total))

if __name__=="__main__":main()
