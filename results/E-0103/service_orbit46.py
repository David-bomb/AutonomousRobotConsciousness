"""Восемь отдельных жадных поездок одного агента по ориентациям каждой учебной карты."""
from collections import Counter
from pathlib import Path
import torch

from service_entry46 import OUT as RUNS,SOURCE
from frontier_data import FOLDER,shape
from protocol import HERE,course,read,digest,SEED
from service_leaf_training import policy
from retry_candidates import rides
from rotation_probe import transformed,action_map

OUT=HERE/"orbit46"
MAPS=[action_map(g%4,g>=4) for g in range(8)]
KEYS=("success","status","steps","shortest","actual_return","bumps","refuels","repairs","services")

def project(row,rec,g):
    # Reconstruct a witnessed winning tape, no consultation of unobserved positions.
    sim=course.CourseRide(row)
    for i,c in enumerate(rec["commands"]):
        assert sim.step(MAPS[g].index(int(c)))[1]==(i+1==rec["steps"])
    actual=sim.record()
    assert all(actual[k]==rec[k] for k in KEYS)
    return actual

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"native/result.json"),orientation=digest(HERE/"rotation_probe.py"),rollout=digest(HERE/"retry_candidates.py"),
        design="Frozen CPU diagnosis on native train only. For each of 960 original train parents reuse native greedy and drive same frozen 46 on seven transformed grids. Transfer successful train tapes back to original orientation physically. Store full outcomes, count additional parent coverage and first divergence on each previously lost native ride. No orientation changes in deployed policy or evaluation."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    net=policy(actor,"cpu")
    counts=Counter()
    hashes={}
    orientation=[0]*8
    for start in range(0,len(rows),8):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=rows[start:start+8]
        if not path.exists():
            variants=[transformed(row,g%4,g>=4) for row in part for g in range(1,8)]
            assert all(shape(v["grid"])==v["geometry"] and v["geometry"] not in excluded for v in variants)
            moved=rides(net,variants,0.,SEED)
            results={}
            for i,row in enumerate(part):
                native=original[row["name"]]
                tapes=[native,*moved[i*7:i*7+7]]
                good={}
                for g,t in enumerate(tapes):
                    if not t["success"]:continue
                    new=project(row,t,g)
                    if g==0:assert new==native
                    j=next((k for k,(a,b) in enumerate(zip(native["commands"],new["commands"])) if a!=b),None)
                    if j is None:assert new==native
                    good[str(g)]=dict(record=new,first=j)
                results[row["task_id"]]=dict(records=tapes,success=good)
            course.register(path,results)
        data=read(path)
        hashes[path.name]=digest(path)
        for row in part:
            v=data[row["task_id"]]
            tapes=v["records"]
            assert tapes[0]==original[row["name"]]
            for g,t in enumerate(tapes):orientation[g]+=t["success"]
            good=v["success"]
            extra=bool(good) and not tapes[0]["success"]
            counts.update(maps=1,won=tapes[0]["success"],rotations=7,commands=sum(t["steps"] for t in tapes[1:]),
                          verified=sum(t["record"]["steps"] for t in good.values()),wins=len(good),covered=int(bool(good)),
                          additional=int(extra),first=int(extra and any(t["first"]==0 for t in good.values())),
                          later=int(extra and any(t["first"]>0 for t in good.values())),all=int(len(good)==8))
        if start%80==0:print(start,dict(counts),flush=True)
    assert counts["covered"]==counts["additional"]+361
    course.register(OUT/"result.json",dict(files=hashes,registration=digest(OUT/"registration.json"),counts=counts,orientation=orientation))
    print(counts,orientation,flush=True)

if __name__=="__main__":main()
