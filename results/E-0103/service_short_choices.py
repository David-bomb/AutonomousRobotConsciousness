"""Восстановить успешные учебные поездки с ровно одним изменённым выбором на картах объезда."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from protocol import HERE,course,read,digest
from service_short_returns import source,verified as alternatives,SOURCE,ROOT,FOLDERS
from service_radial47 import policy
from review_revision import active_registration
from policy_impl import batch,encode

OUT=HERE/"short-choices-v1"


def inspect_ride(row,tape,change,desired):
    ride=course.CourseRide(row)
    states={}
    visible=False
    inputs=[]
    info=[]
    conflict=False
    for j,c in enumerate(tape["commands"]):
        v=ride.view()
        if v in states and states[v]!=int(c):
            conflict=True
        states[v]=int(c)
        now=any("F" in s or "R" in s for s in v.window)
        visible|=now
        inputs.append(encode(v))
        info.append((j,int(c),int(j==change),row["group"],row["band"],int(visible),int(now),tape["actual_return"]))
        assert ride.step(int(c))[1]==(j+1==tape["steps"])
    assert ride.record()==tape and tape["success"]
    assert change<0 or int(tape["commands"][change])==desired
    return conflict,inputs,info


def select(mode):
    rows,tapes=source(mode)
    z,(a,b,r),_=alternatives(mode)
    q=z["q"]
    gap=q.max(1,keepdim=True).values-q
    records=[]
    excluded=[]
    counts=Counter()
    examples=[]
    details=[]
    for i,(row,t) in enumerate(zip(rows,tapes,strict=True)):
        if (HERE/"verified-target.json").exists():return None
        kind="optional" if not row["required"]else "mandatory"
        counts[kind+"_maps"]+=1
        if t["success"]:
            choices=[(-1,-1,t,0.)]
            counts[kind+"_original"]+=1
        else:
            idx=torch.where(z["index"]==i)[0]
            assert torch.equal(z["step"][idx],torch.arange(len(idx)))
            win=torch.nonzero(r[idx]>0).tolist()
            if not win:
                counts[kind+"_unresolved"]+=1
                excluded.append([i,"no_win"])
                continue
            counts[kind+"_possible"]+=1
            bundle=json.loads(gzip.decompress((ROOT/mode/f"{i:04d}.json.gz").read_bytes()))
            assert bundle["task"]==row["task_id"]
            wins={(j,c):v for j,c,v in bundle["records"] if v["success"]}
            assert set(wins)==set(map(tuple,win))
            choices=sorted([(j,c,wins[j,c],float(gap[idx[j],c])) for j,c in win],
                key=lambda u:(u[3],-u[2]["actual_return"],u[0],u[1]))
        for rank,(step,cmd,chosen,distance)in enumerate(choices):
            conflict,inputs,info=inspect_ride(row,chosen,step,cmd)
            if conflict:
                assert not t["success"]
                counts[kind+"_conflicting_candidates"]+=1
                continue
            if step>=0:
                assert chosen["commands"].startswith(t["commands"][:step]+str(cmd))
                assert int(t["commands"][step])!=cmd and distance>=0
                counts[kind+"_rescued"]+=1
                counts[kind+"_first"]+=int(step==0)
                counts[kind+"_later"]+=int(step>0)
                counts[kind+"_before"]+=int(not info[step][5])
                counts[kind+"_near"]+=info[step][6]
                counts[kind+"_later_unseen"]+=int(not info[step][5] and step>0)
                counts[kind+"_another"]+=int(rank>0)
            records.append(dict(index=i,task=row["task_id"],ride=chosen,change=step,logit_gap=distance,rank=rank))
            examples.extend(inputs)
            details.extend((i,*v)for v in info)
            break
        else:
            counts[kind+"_all_conflict"]+=1
            excluded.append([i,"conflict"])
    assert len(records)+len(excluded)==500
    for kind,n in (("mandatory",400),("optional",100)):
        assert counts[kind+"_maps"]==n
        assert counts[kind+"_rescued"]+counts[kind+"_all_conflict"]==counts[kind+"_possible"]
        assert counts[kind+"_original"]+counts[kind+"_possible"]+counts[kind+"_unresolved"]==n
    return records,excluded,counts,examples,details


def checked(mode):
    folder=OUT/mode
    summary=read(folder/"result.json")
    reg=active_registration(folder/"registration.json")
    if (summary["registration"]!=digest(folder/"registration.json") or reg["driver"]!=digest(Path(__file__))
            or reg["actor"]!=digest(SOURCE/"weights.pt") or reg["train"]!=digest(FOLDERS[mode]/"train.json")
            or reg["mode"]!=mode or reg["source"]!=digest(ROOT/mode/"result.json")
            or reg["collector"]!=digest(HERE/"service_short_returns.py")
            or summary["selected"]!=digest(folder/"selected.json")
            or summary["views"]!=digest(folder/"views.npz")):
        raise ValueError(f"Changed short choice inputs for {mode}")
    with np.load(folder/"views.npz",allow_pickle=False) as t:
        values={k:torch.from_numpy(t[k])for k in t.files}
    assert torch.equal(values["q"].argmax(1)!=values["action"],values["change"]>0)
    return values


@torch.inference_mode()
def compile_views(mode):
    folder=OUT/mode
    course.register(folder/"registration.json",dict(driver=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),
        source=digest(ROOT/mode/"result.json"),train=digest(FOLDERS[mode]/"train.json"),mode=mode,
        collector=digest(HERE/"service_short_returns.py"),design="All original winners plus the smallest gap physical "
        "single-command rescue on each train map admitting a consistent tape. Break ties by measured return, step, "
        "then command. Discard conflicting commands on identical views and count them separately. Only the public "
        "window establishes whether a service has been seen. Physical replay and recomputation of all decisions."))
    result=select(mode)
    if result is None:return
    records,missed,counts,inputs,details=result
    course.register(folder/"selected.json",dict(records=records,missed=missed))
    net=policy(SOURCE/"weights.pt","cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    try:
        q=torch.cat([net(*batch(inputs[j:j+32],"cpu")) for j in range(0,len(inputs),32)])
    finally:
        hook.remove()
    x=torch.cat(captured)
    values=np.asarray(details)
    columns=("index","step","action","change","group","band","seen","near","reward")
    data={name:values[:,i].astype(np.int64 if name!="reward" else np.float32)for i,name in enumerate(columns)}
    diff=q.argmax(1).numpy()!=data["action"]
    assert np.array_equal(diff,data["change"]>0)
    assert int(diff.sum())==counts["mandatory_rescued"]+counts["optional_rescued"]
    data.update(q=q.numpy(),head=x.numpy())
    assert np.array_equal(data["near"]>0,data["head"][:,552:615].reshape(-1,9,7)[:,:,5:].sum((1,2))>0)
    file=folder/"views.npz"
    if not file.exists():
        tmp=folder/"views-temp.npz"
        np.savez(tmp,**data)
        tmp.replace(file)
    with np.load(file,allow_pickle=False)as t:
        assert all(np.array_equal(data[k],t[k])for k in t.files)
    counts.update(steps=len(q),tapes=len(records))
    course.register(folder/"result.json",dict(registration=digest(folder/"registration.json"),counts=counts,
        selected=digest(folder/"selected.json"),views=digest(file)))
    checked(mode)
    print(mode,dict(counts),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    assert sys.argv[1:] and all(p in FOLDERS for p in sys.argv[1:])
    for name in sys.argv[1:]:
        if (HERE/"verified-target.json").exists():break
        compile_views(name)
