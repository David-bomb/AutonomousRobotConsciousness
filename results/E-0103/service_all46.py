"""Все однокомандные замены при первом вхождении в наблюдение в неудачной учебной поездке 46."""
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from service_entry46 import OUT as RUNS,SOURCE
from service_head46_bank import OUT as BANK
from service_memory46_training import load
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from teacher_fork_probe import choose_many

OUT=HERE/"all46"
WIDTH=12

def collect(net,row,tape,steps):
    base=course.CourseRide(row)
    data=[]
    cache={}
    observed=set()
    work=[]
    def finish():
        active=[e for group in work for e,done in group if not done]
        while active:
            vs=[e.view() for e in active]
            choose_many(net,vs,cache)
            active=[e for e,v in zip(active,vs,strict=True) if not e.step(cache[v])[1]]
        for group in work:
            data.append([e.record() if e is not None else tape for e,_ in group])
        work.clear()
    idx=0
    for j,c in enumerate(tape["commands"]):
        view=base.view()
        if view not in observed:
            assert steps[idx]==j
            observed.add(view)
            idx+=1
            choose_many(net,[view],cache)
            assert cache[view]==int(c)
            options=[]
            for a in range(8):
                if a==int(c):
                    options.append((None,True))
                else:
                    sim=copy.deepcopy(base)
                    assert sim.view()==view
                    options.append((sim,sim.step(a)[1]))
            work.append(options)
            if len(work)==WIDTH:finish()
        assert cache[view]==int(c)
        assert base.step(int(c))[1]==(j+1==tape["steps"])
    finish()
    assert base.record()==tape and len(data)==len(steps)
    return data

def check(row,tape,steps,records,counts):
    earliest=None
    for step,group in zip(steps,records,strict=True):
        assert len(group)==8
        greedy=int(tape["commands"][step])
        assert group[greedy]==tape
        recovered=False
        for a,t in enumerate(group):
            assert t["name"]==row["name"] and t["commands"].startswith(tape["commands"][:step]+str(a))
            assert t["steps"]==len(t["commands"])
            assert .85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.
            if a==greedy:continue
            counts.update(alternatives=1,commands=t["steps"],shared_prefix=step,wins=t["success"])
            if t["success"]:
                recovered=True
                if earliest is None:
                    earliest=step
                    sim=course.CourseRide(row)
                    for i,c in enumerate(t["commands"]):
                        assert sim.step(int(c))[1]==(i+1==t["steps"])
                    assert sim.record()==t
        counts.update(states=1,correctable=int(recovered))
    counts.update(maps=1,parents=int(earliest is not None),first=int(earliest==0))

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"native/result.json"),cached=digest(BANK/"result.json"),collector=digest(HERE/"teacher_fork_probe.py"),width=WIDTH,
        design="Frozen CPU 46. Native train only. For each of 599 unsuccessful original episodes take every unique BlindView at first occurrence. Verify baseline actions and replay to termination. Seven independent alternatives on copied identical simulator state; frozen greedy continuation, never override again. Replay first positive per map from start, compare every previously measured return. Keep full outcomes, no update or hidden policy inputs. Counts of commands include shared prefixes separately."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    z=load()
    index,step,known,old,won=[z[k].numpy() for k in ("index","step","sources","rewards","won")]
    known=known.any(1)
    returns=np.zeros_like(old)
    net=policy(actor,"cpu")
    counts=Counter()
    hashes={}
    for i,row in enumerate(rows):
        if (HERE/"verified-target.json").exists():return
        t=original[row["name"]]
        if t["success"]:continue
        idx=np.flatnonzero(index==i)
        assert len(idx)>0 and not won[idx].any()
        steps=step[idx].tolist()
        f=OUT/f"{i:04d}.json.gz"
        if not f.exists():
            records=collect(net,row,t,steps)
            tmp=f.with_suffix(".tmp")
            obj=dict(task=row["task_id"],steps=steps,records=records)
            tmp.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),compresslevel=3,mtime=0))
            tmp.replace(f)
        hashes[f.name]=digest(f)
        saved=json.loads(gzip.decompress(f.read_bytes()))
        assert saved["steps"]==steps and saved["task"]==row["task_id"]
        check(row,t,steps,saved["records"],counts)
        returns[idx]=[[u["actual_return"] for u in group] for group in saved["records"]]
        assert np.array_equal(returns[idx][known[idx]],old[idx][known[idx]])
        counts.update(matched=int(known[idx].sum()))
        if counts["maps"]%20==1:print(i,dict(counts),flush=True)
    assert counts["maps"]==599 and counts["states"]==23717 and counts["alternatives"]==23717*7
    f=OUT/"returns.npy"
    if not f.exists():
        tmp=OUT/"writing.npy"
        np.save(tmp,returns)
        tmp.replace(f)
    assert np.array_equal(returns,np.load(f,allow_pickle=False))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes,data=digest(f)))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
