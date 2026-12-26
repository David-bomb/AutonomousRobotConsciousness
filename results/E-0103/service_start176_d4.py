"""Все первые действия сети 176 на восьми ориентациях исходных учебных карт."""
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

from service_start49 import collect
from service_startdelta49 import ACTOR,TAG,DATA,data as native

OUT=HERE/"start176-d4"
N=4
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=ACTOR/"weights.pt"
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(ACTOR/"summary.json")["dev"]==49
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        collector=digest(HERE/"teacher_fork_probe.py"),rotate=digest(HERE/"rotation_probe.py"),verify=digest(HERE/"service_orbit46.py"),
        source=digest(ACTOR/"summary.json"),earlier=digest(DATA/TAG/"result.json"),first=digest(HERE/"service_start49.py"),
        reference=digest(HERE/"service_startdelta49.py"),batch=N,orientations=8,
        design="Frozen GRPO phase 176 checkpoint. 960 native train parents in four rotations and four reflections. "
        "Execute all eight physical first actions and use actual frozen greedy continuation in that orientation. "
        "Record 61440 outcomes and cross-check 7680 with the original orientation. For every winning tape, invert "
        "transform and physically replay from the original start. Separately check whether just the mapped first "
        "action works on the unmodified actor. Keep all variants of a parent together, native index % 5 == 0 "
        "diagnostic only. No map changes at evaluation or inference."))
    ref=native("cpu")
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(set(row["task_id"] for row in rows))==960 and all("train" in row["name"] for row in rows)
    net=policy(actor,"cpu")
    counts=[Counter() for g in range(8)]
    hashes={}
    parents=Counter()
    for i in range(0,len(rows),N):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.json.gz"
        part=rows[i:i+N]
        rotated=[transformed(row,g%4,g>=4) if g else row for row in part for g in range(8)]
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
            assert x.shape==(N*8,627) and torch.all(x[:,623]==1)
            tmp=features.with_suffix(".tmp.npz")
            reward=np.array([[t["actual_return"] for t in v["rides"]] for v in rec],dtype=np.float32)
            np.savez(tmp,head=x.numpy(),q=q.numpy(),r=reward)
            tmp.replace(features)
        hashes[features.name]=digest(features)
        with np.load(features,allow_pickle=False) as data:
            data_head=data["head"]
            assert data_head.shape==(N*8,627)
            assert data["q"].argmax(1).tolist()==[v["greedy"] for v in rec]
            assert np.array_equal(data["r"],np.array([[t["actual_return"] for t in v["rides"]] for v in rec],dtype=np.float32))
        for j,(row,v) in enumerate(zip(rotated,rec,strict=True)):
            source_row=part[j//8]
            g=j%8
            if g==0:
                choices=set()
                current=i+j//8
                assert v["greedy"]==int(ref["a"][current])
                assert np.array_equal(np.array([t["actual_return"] for t in v["rides"]],dtype=np.float32),ref["r"][current].numpy())
                assert np.max(np.abs(data_head[j]-ref["x"][current].numpy()))<2.e-5
            won=0
            assert len(v["rides"])==8
            for a,t in enumerate(v["rides"]):
                assert t["name"]==row["name"] and t["commands"][0]==str(a)
                assert t["steps"]==len(t["commands"])
                assert .85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.
                if t["success"]:
                    actual=project(source_row,t,g)
                    action=int(actual["commands"][0])
                    assert action_map(g%4,g>=4)[action]==a
                    choices.add(action)
                    counts[g].update(first_alone=int(ref["r"][current,action]>0))
                    won+=1
                counts[g].update(trials=1,commands=t["steps"],wins=t["success"])
            greedy=v["rides"][v["greedy"]]["success"]
            counts[g].update(maps=1,greedy=greedy,solvable=int(won>0),mixed=int(0<won<8))
            if g==0:original=choices.copy()
            if g==7:parents.update(maps=1,any=int(bool(choices)),more=int(len(choices)>len(original)),added=int(bool(choices) and not original))
        if i%80==0:print(i,dict(parents),dict(counts[0]),flush=True)
    assert sum(c["trials"] for c in counts)==61440
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=hashes,counts=counts,parents=parents))
    print(dict(parents),counts,flush=True)

def verified():
    reg=read(OUT/"registration.json")
    result=read(OUT/"result.json")
    assert result["registration"]==digest(OUT/"registration.json") and reg["code"]==digest(Path(__file__))
    assert reg["actor"]==digest(ACTOR/"weights.pt") and reg["earlier"]==digest(DATA/TAG/"result.json")
    assert reg["source"]==digest(ACTOR/"summary.json") and reg["train"]==digest(FOLDER/"train.json")
    for key,f in (("collector","teacher_fork_probe"),("rotate","rotation_probe"),("verify","service_orbit46"),
                  ("first","service_start49"),("reference","service_startdelta49")):
        assert reg[key]==digest(HERE/(f+".py"))
    assert len(result["files"])==2*960//N
    batches=[]
    for i in range(0,960,N):
        file=OUT/f"{i:04d}.json.gz"
        archive=file.with_suffix(".npz")
        for p in (file,archive):assert result["files"][p.name]==digest(p)
        with np.load(archive,allow_pickle=False)as data:
            batches.append(tuple(torch.from_numpy(data[k])for k in ("head","q","r")))
    x,q,r=[torch.cat(items)for items in zip(*batches,strict=True)]
    assert x.shape==(960*8,627) and q.shape==r.shape==(960*8,8)
    assert torch.isfinite(x).all() and torch.isfinite(q).all() and (x[:,623]==1).all()
    assert ((r==0)|((r>=.85)&(r<=1))).all()
    start=native("cpu")
    assert torch.equal(r[::8],start["r"]) and torch.equal(q[::8].argmax(1),start["a"])
    for g,c in enumerate(result["counts"]):
        won=r[g::8]>0
        assert int(won.gather(1,q[g::8].argmax(1,keepdim=True)).sum())==c["greedy"]
        assert int(won.any(1).sum())==c["solvable"] and int(won.sum())==c["wins"]
        order=action_map(g%4,g>=4)
        assert int((won[:,order]&(start["r"]>0)).sum())==c["first_alone"]
    return start,x,q,r


if __name__=="__main__":
    assert sys.argv[1:]==[]
    main()
    if (OUT/"result.json").exists():verified()
