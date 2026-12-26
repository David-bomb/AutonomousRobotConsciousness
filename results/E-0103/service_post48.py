"""Подготовить измеренные возвраты после GRPO на всех исходных картах train."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from service_start48 import SOURCE,OUT as TRIAL,N
from service_near48 import collect
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode
from rotation_probe import transformed
from service_orbit46 import project

GAP=.50
OUT=HERE/"post48"

def rows_of(g):
    assert g in range(4)
    native=read(FOLDER/"train.json")["native"]
    assert len(native)==len(set(row["task_id"] for row in native))==960 and all("train" in row["name"] for row in native)
    rows=[transformed(row,g,False) if g else row for row in native]
    first=[]
    result=read(TRIAL/"result.json")
    assert result["registration"]==digest(TRIAL/"registration.json")
    assert read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    assert read(TRIAL/"registration.json")["train"]==digest(FOLDER/"train.json")
    for start in range(0,len(rows),N):
        path=TRIAL/f"{start:04d}.json.gz"
        assert digest(path)==result["files"][path.name]
        first.extend(json.loads(gzip.decompress(path.read_bytes()))[g::4])
    tapes=[v["rides"][v["greedy"]] for v in first]
    assert sum(t["success"]for t in tapes)==result["counts"][g]["greedy"]
    assert all(row["name"]==t["name"] for row,t in zip(rows,tapes,strict=True))
    return native,rows,tapes,first

def capture(net,rows,tapes,start):
    examples=[]
    index=[]
    step=[]
    action=[]
    won=[]
    for i in range(start,start+20):
        row,t=rows[i],tapes[i]
        sim=course.CourseRide(row)
        seen=set()
        for j,c in enumerate(t["commands"]):
            v=sim.view()
            if v in seen:
                assert not t["success"]
                break
            seen.add(v)
            examples.append(encode(v))
            action.append(int(c))
            index.append(i)
            step.append(j)
            won.append(t["success"])
            assert sim.step(int(c))[1]==(j+1==t["steps"])
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    q=torch.cat([net(*batch(examples[j:j+32],"cpu")) for j in range(0,len(examples),32)])
    hook.remove()
    feat=torch.cat(captured)
    assert q.argmax(1).tolist()==action
    return dict(head=feat.numpy(),q=q.numpy(),action=np.array(action),index=np.array(index),step=np.array(step),won=np.array(won))

def mask(z):
    q=z["q"]
    allowed=q.max(1,keepdims=True)-q<=GAP
    second=np.argsort(-q,axis=1,kind="stable")[:,1]
    allowed[np.arange(len(allowed)),second]=True
    allowed[z["step"]==0]=True
    allowed[np.arange(len(allowed)),z["action"]]=False
    assert (allowed[z["step"]==0].sum(1)==7).all()
    assert (allowed.sum(1)>=1).all()
    return allowed

def merged(root,hashes):
    data=[]
    for j in range(0,960,20):
        path=root/f"{j:04d}.npz"
        assert digest(path)==hashes[path.name]
        with np.load(path,allow_pickle=False) as t:data.append({k:t[k]for k in t.files})
    z={k:np.concatenate([d[k]for d in data],axis=0) for k in data[0]}
    assert z["head"].shape==(len(z["step"]),627) and np.array_equal(z["q"].argmax(1),z["action"])
    assert np.array_equal(z["index"][z["step"]==0],np.arange(960))
    return z

@torch.inference_mode()
def main(g):
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    root=OUT/str(g)
    if (HERE/"verified-target.json").exists():return
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(SOURCE/"summary.json")["dev"]==48
    course.register(root/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),collector=digest(HERE/"service_near48.py"),helper=digest(HERE/"teacher_fork_probe.py"),
        verify=digest(HERE/"service_orbit46.py"),rotation=g,gap=GAP,design="Use frozen GRPO 48 and physically executed first actions from phase 150 in the specified orientation of 960 train geometries. On each later state before first repeated public view, try at least runner-up and all non-greedy actions within 0.50 logits, on BOTH winners and failures. Identical greedy continuation. Physically replay every successful alternative on original train. Unknown moves are outside coverage. CPU, no parameter updates."))
    original,rows,tapes,first=rows_of(g)
    net=policy(actor,"cpu")
    hashes={}
    for start in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        path=root/f"{start:04d}.npz"
        if not path.exists():
            features=capture(net,rows,tapes,start)
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,**features)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        if start%200==0:print("capture",start,flush=True)
    z=merged(root,hashes)
    allowed=mask(z)
    after=allowed.copy()
    after[z["step"]==0]=False
    counts=Counter(states=len(z["step"]))
    reward=np.zeros_like(z["q"])
    for i,(row,tape) in enumerate(zip(rows,tapes,strict=True)):
        if (HERE/"verified-target.json").exists():return
        idx=np.flatnonzero(z["index"]==i)
        assert np.array_equal(z["step"][idx],np.arange(len(idx)))
        if tape["success"]:
            assert len(idx)==tape["steps"]
            reward[idx[-1],z["action"][idx[-1]]]=tape["actual_return"]
        f=root/f"{i:04d}.json.gz"
        if not f.exists():
            records=collect(net,row,tape,z["step"][idx],after[idx])
            tmp=f.with_suffix(".tmp")
            obj=dict(task=row["task_id"],records=records)
            tmp.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),compresslevel=3,mtime=0))
            tmp.replace(f)
        hashes[f.name]=digest(f)
        saved=json.loads(gzip.decompress(f.read_bytes()))
        assert saved["task"]==row["task_id"]
        rec=[[0,a,t] for a,t in enumerate(first[i]["rides"]) if a!=first[i]["greedy"]]+saved["records"]
        assert [x[:2]for x in rec]==np.argwhere(allowed[idx]).tolist()
        seen=set()
        kind="retain" if tape["success"] else "rescue"
        for step,a,t in rec:
            assert t["name"]==row["name"] and t["commands"].startswith(tape["commands"][:step]+str(a))
            assert t["steps"]==len(t["commands"])
            assert .85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.
            reward[idx[step],a]=t["actual_return"]
            counts.update(alternatives=1,commands=t["steps"],shared_prefix=step,wins=t["success"])
            counts.update({kind+"_attempt":1,kind+"_win":t["success"],kind+"_later_win":int(step>0)*t["success"]})
            if step>0:counts.update(new_alternatives=1,new_commands=t["steps"]-step)
            if t["success"]:
                seen.add(step)
                projected=project(original[i],t,g)
                assert projected["success"]
                if not g:assert projected==t
        counts.update(maps=1,original=tape["success"])
        counts.update({kind+"_parents":int(bool(seen)),kind+"_first":int(0 in seen),kind+"_later":int(any(seen))})
        if i%50==0:print(g,i,dict(counts),flush=True)
    assert counts["maps"]==960 and counts["alternatives"]==int(allowed.sum()) and counts["original"]==sum(t['success']for t in tapes)
    assert np.count_nonzero(reward)==counts['original']+counts["wins"]
    f=root/"returns.npy"
    if not f.exists():
        tmp=root/"writing.npy"
        np.save(tmp,reward)
        tmp.replace(f)
    assert np.array_equal(reward,np.load(f,allow_pickle=False))
    course.register(root/"result.json",dict(registration=digest(root/"registration.json"),counts=counts,files=hashes,data=digest(f)))
    print(dict(counts),flush=True)

if __name__=="__main__":
    for arg in sys.argv[1:]:
        assert arg in ("0","1","2","3")
        main(int(arg))
