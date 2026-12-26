"""Сопоставить две подготовки с 49 финишами на тех же поворотах train, что и у 48."""
import sys
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from service_leaf_training import policy
from service_stuck_profile import degrees
from teacher_fork_probe import choose_many
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode
from rotation_probe import transformed,action_map
from service_orbit46 import project

ROOT=HERE/"start49"
TAGS=("minus100","minus50")
N=8

def collect(net,part):
    initial=[course.CourseRide(row).view() for row in part]
    cache={}
    choose_many(net,initial,cache)
    sims=[]
    active=[]
    for row,v in zip(part,initial,strict=True):
        group=[]
        ok=0
        for a in range(8):
            sim=course.CourseRide(row)
            assert sim.view()==v
            done=sim.step(a)[1]
            ok+=int(sim.view().moved)
            if not done:active.append(sim)
            group.append(sim)
        assert ok==degrees(v)>=1
        sims.append(group)
    while active:
        vs=[e.view() for e in active]
        choose_many(net,vs,cache)
        active=[e for e,v in zip(active,vs,strict=True) if not e.step(cache[v])[1]]
    return [dict(greedy=cache[v],rides=[e.record() for e in group]) for v,group in zip(initial,sims,strict=True)]

@torch.inference_mode()
def main(tag):
    assert tag in TAGS
    SOURCE=HERE/"drop48"/tag/"0"
    OUT=ROOT/tag
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(SOURCE/"summary.json")["dev"]==49
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        collector=digest(HERE/"teacher_fork_probe.py"),rotate=digest(HERE/"rotation_probe.py"),verify=digest(HERE/"service_orbit46.py"),
        source=digest(SOURCE/"config.json"),choice=digest(HERE/"drop48/registration.json"),
        design="Frozen phase 170 leader prior to new GRPO, 960 native train parents in four rotations each. Exercise eight physical first actions and use actual frozen greedy continuation in the current orientation. Record all 30720 outcomes. For each winning tape transform back and physically replay from native train start. No map changes during inference or dev."))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(set(row["task_id"] for row in rows))==960 and all("train" in row["name"] for row in rows)
    net=policy(actor,"cpu")
    counts=[Counter() for g in range(4)]
    hashes={}
    parents=Counter()
    for i in range(0,len(rows),N):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.json.gz"
        part=rows[i:i+N]
        rotated=[transformed(row,g,False) if g else row for row in part for g in range(4)]
        if not path.exists():
            rec=collect(net,rotated)
            tmp=path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(rec,separators=(",",":")).encode(),compresslevel=3,mtime=0))
            tmp.replace(path)
        hashes[path.name]=digest(path)
        rec=json.loads(gzip.decompress(path.read_bytes()))
        features=path.with_suffix(".npz")
        if not features.exists():
            captured=[]
            hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
            q=net(*batch([encode(course.CourseRide(row).view()) for row in rotated],"cpu"))
            hook.remove()
            assert q.argmax(1).tolist()==[v["greedy"] for v in rec]
            x=torch.cat(captured)
            assert x.shape==(N*4,627) and torch.all(x[:,623]==1)
            tmp=features.with_suffix(".tmp.npz")
            reward=np.array([[t["actual_return"] for t in v["rides"]] for v in rec],dtype=np.float32)
            np.savez(tmp,head=x.numpy(),q=q.numpy(),r=reward)
            tmp.replace(features)
        hashes[features.name]=digest(features)
        with np.load(features,allow_pickle=False) as data:
            assert data["q"].argmax(1).tolist()==[v["greedy"] for v in rec]
            assert np.array_equal(data["r"],np.array([[t["actual_return"] for t in v["rides"]] for v in rec],dtype=np.float32))
        for j,(row,v) in enumerate(zip(rotated,rec,strict=True)):
            native=part[j//4]
            g=j%4
            if g==0:choices=set()
            won=0
            assert len(v["rides"])==8
            for a,t in enumerate(v["rides"]):
                assert t["name"]==row["name"] and t["commands"][0]==str(a)
                assert t["steps"]==len(t["commands"])
                assert .85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.
                if t["success"]:
                    actual=project(native,t,g)
                    choices.add(int(actual["commands"][0]))
                    won+=1
                counts[g].update(trials=1,commands=t["steps"],wins=t["success"])
            greedy=v["rides"][v["greedy"]]["success"]
            counts[g].update(maps=1,greedy=greedy,solvable=int(won>0),mixed=int(0<won<8))
            if g==0:original=choices.copy()
            if g==3:parents.update(maps=1,any=int(bool(choices)),more=int(len(choices)>len(original)),added=int(bool(choices) and not original))
        if i%80==0:print(i,dict(parents),dict(counts[0]),flush=True)
    assert sum(c["trials"] for c in counts)==30720
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=hashes,counts=counts,parents=parents))
    print(dict(parents),counts,flush=True)

if __name__=="__main__":
    assert sys.argv[1:]
    for tag in sys.argv[1:]:main(tag)
