"""Альтернативы на собственных поездках 48. Только учебный банк, без изменения весов."""
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from service_train48 import OUT as BANK,SOURCE
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from teacher_fork_probe import choose_many

OUT=HERE/"near48"
GAP=.50

def inputs():
    source=read(BANK/"result.json")
    assert digest(BANK/"registration.json")==source["registration"]
    assert read(BANK/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    assert read(BANK/"registration.json")["train"]==digest(FOLDER/"train.json")
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in r["name"] for r in rows)
    data=[]
    tapes=[]
    for start in range(0,960,20):
        f=BANK/f"{start:04d}.json"
        g=f.with_suffix(".npz")
        assert digest(f)==source["files"][f.name] and digest(g)==source["features"][g.name]
        tapes.extend(read(f))
        with np.load(g,allow_pickle=False) as t:data.append({k:t[k] for k in t.files})
    z={k:np.concatenate([d[k] for d in data],axis=0) for k in data[0]}
    assert z["head"].shape==(source['counts']['states'],627) and np.array_equal(z["q"].argmax(1),z["action"])
    assert np.array_equal(z["index"][z["step"]==0],np.arange(960))
    assert all(r["name"]==t["name"] for r,t in zip(rows,tapes,strict=True))
    allowed=(z["q"].max(1,keepdims=True)-z["q"]<=GAP)|(z["step"][:,None]==0)
    allowed[np.arange(len(allowed)),z["action"]]=False
    allowed[z["won"]>0]=False
    assert (allowed[(z["step"]==0)&(z["won"]==0)].sum(1)==7).all()
    assert int(allowed.sum())>0
    return rows,tapes,z,allowed

def collect(net,row,tape,steps,masks):
    base=course.CourseRide(row)
    states={}
    scratch={}
    for j,c in enumerate(tape["commands"]):
        view=base.view()
        if j<len(steps):
            assert steps[j]==j and view not in scratch
            scratch[view]=int(c)
            for a in np.flatnonzero(masks[j]).tolist():
                other=copy.deepcopy(base)
                assert a!=int(c) and other.view()==view
                states[j,a]=(other,other.step(a)[1])
        assert scratch[view]==int(c)
        assert base.step(int(c))[1]==(j+1==tape["steps"])
    assert base.record()==tape
    active=[e for e,done in states.values() if not done]
    while active:
        views=[e.view() for e in active]
        choose_many(net,views,scratch)
        active=[e for e,v in zip(active,views,strict=True) if not e.step(scratch[v])[1]]
    return [[j,a,e.record()] for (j,a),(e,_) in states.items()]

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    rows,tapes,z,allow=inputs()
    actor=SOURCE/"weights.pt"
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(BANK/"result.json"),collector=digest(HERE/"teacher_fork_probe.py"),gap=GAP,
        design="All 960 native train rides. Retain the reference rewards only on winners. On failures check all alternatives at first view. At every later unique public view, up to first repeat, probe commands within 0.50 logits of greedy. Resume identical 48 policy after one intervention. Physically replay all positive alternatives from start. Unmeasured alternatives excluded, not observed failures. CPU inference only."))
    net=policy(actor,"cpu")
    counts=Counter()
    hashes={}
    returns=np.zeros_like(z["q"])
    for i,(row,tape) in enumerate(zip(rows,tapes,strict=True)):
        if (HERE/"verified-target.json").exists():return
        idx=np.flatnonzero(z["index"]==i)
        assert np.array_equal(z["step"][idx],np.arange(len(idx)))
        if tape["success"]:
            assert len(idx)==tape["steps"]
            returns[idx[-1],z["action"][idx[-1]]]=tape["actual_return"]
        f=OUT/f"{i:04d}.json.gz"
        if not f.exists():
            records=collect(net,row,tape,z["step"][idx],allow[idx])
            tmp=f.with_suffix(".tmp")
            obj=dict(task=row["task_id"],records=records)
            tmp.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),compresslevel=3,mtime=0))
            tmp.replace(f)
        hashes[f.name]=digest(f)
        saved=json.loads(gzip.decompress(f.read_bytes()))
        assert saved["task"]==row["task_id"]
        rec=saved["records"]
        assert [x[:2] for x in rec]==np.argwhere(allow[idx]).tolist()
        seen=set()
        for step,a,t in rec:
            assert t["name"]==row["name"] and t["commands"].startswith(tape["commands"][:step]+str(a))
            assert t["steps"]==len(t["commands"])
            assert .85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.
            returns[idx[step],a]=t["actual_return"]
            counts.update(alternatives=1,commands=t["steps"],shared_prefix=step,wins=t["success"])
            kind="retain" if tape["success"] else "rescue"
            counts.update({kind+"_attempt":1,kind+"_win":t["success"],kind+"_later_win":int(step>0)*t["success"]})
            if t["success"]:
                seen.add(step)
                sim=course.CourseRide(row)
                for j,c in enumerate(t["commands"]):
                    assert sim.step(int(c))[1]==(j+1==t["steps"])
                assert sim.record()==t
        counts.update(maps=1,original=tape["success"])
        counts.update({kind+"_parents":int(bool(seen)),kind+"_first":int(0 in seen),kind+"_later":int(any(seen))})
        if i%50==0:print(i,dict(counts),flush=True)
    assert counts["maps"]==960 and counts["alternatives"]==int(allow.sum()) and counts["original"]==sum(t['success'] for t in tapes)
    assert np.count_nonzero(returns)==counts['original']+counts["wins"]
    f=OUT/"returns.npy"
    if not f.exists():
        tmp=OUT/"writing.npy"
        np.save(tmp,returns)
        tmp.replace(f)
    assert np.array_equal(returns,np.load(f,allow_pickle=False))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes,data=digest(f)))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
