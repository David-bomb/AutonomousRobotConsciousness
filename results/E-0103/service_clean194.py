"""Сверить и сократить повторяющиеся фрагменты успешных учебных маршрутов 194."""
from collections import defaultdict, Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch

from protocol import HERE,course,digest,read
from service_requiredtransfer194 import RUN,OUT as PROBE,FOLDER
from service_guard49 import ACTOR,policy
from policy_impl import batch,encode

OUT=HERE/"clean194"


def register():
    src=read(PROBE/"gaps.json")
    assert src["driver"]==digest(HERE/"service_requiredgaps194.py")
    assert src["phase"]==digest(RUN/"complete.json") and src["train"]==digest(FOLDER/"train.json")
    assert src["verified"]==digest(PROBE/"result.json")
    for name,value in src["files"].items():assert digest(HERE/"runs"/name/"groups.jsonl")==value
    assert digest(ACTOR/"weights.pt")==read(ACTOR/"dev-native-cpu-replay.json")["weights"]
    course.register(OUT/"registration.json",dict(driver=digest(Path(__file__)),actor=digest(ACTOR/"weights.pt"),
        source=digest(PROBE/"gaps.json"),train=src["train"],device="cpu",
        design="Unique sampled successful tapes of required detour training rows in phase 194. Compare filtering "
        "inconsistent tapes to dropping an exact visible-input repeat up to its last occurrence. No searches "
        "or alternative actions. Replay from the original start, fail closed on changed inputs or outcomes. "
        "Keep successful records and all rejected pairs. For analysis cache the 627 frozen head inputs from "
        "the actor in 176. This does not train the network or change the interface."))
    return src["samples"]


def key(view):
    cells,geom,local=view
    return (cells.tobytes(),tuple(geom),local.tobytes())


def trace(row,cmds):
    env=course.CourseRide(row)
    data=[]
    for i,c in enumerate(cmds):
        v=encode(env.view())
        data.append(v)
        if env.step(int(c))[1]:return env.record(),data
    return None,data


def shorten(cmds,views):
    keys=list(map(key,views))
    last={k:i for i,k in enumerate(keys)}
    indexes=[]
    i=0
    while i<len(keys):
        i=last[keys[i]]
        indexes.append(i)
        i+=1
    assert len({keys[i]for i in indexes})==len(indexes)
    return "".join(cmds[i]for i in indexes),indexes


def find_conflicts(cmds,views):
    votes=defaultdict(Counter)
    for c,v in zip(cmds,views,strict=True):votes[key(v)][c]+=1
    return sum(sum(k.values())-max(k.values())for k in votes.values())


def forward(net,views):
    parts=[]
    def grab(layer,tensors):
        parts.append(tensors[0].detach().clone())
    handle=net.head.register_forward_pre_hook(grab)
    try:
        values=torch.cat([net(*batch(views[i:i+32],"cpu")) for i in range(0,len(views),32)])
    finally:
        handle.remove()
    data=torch.cat(parts)
    assert data.shape==(len(views),627)
    assert torch.allclose(net.head(data),values,atol=2.e-5)
    return data,values


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    samples=register()
    if (OUT/"result.json").exists():
        verify()
        return
    bank={v["task_id"]:v for v in read(FOLDER/"train.json")["native"]}
    assert len(bank)==960 and all("train"in v["name"]for v in bank.values())
    distinct={}
    for s in samples:
        row=bank[s["task"]]
        if s["lesson"]=="ordinary":
            assert row["shortest"]==row["feasible_length"]
            continue
        assert row["shortest"]<row["feasible_length"]
        distinct[(s["task"],s["commands"])]=s
    assert len(distinct)==56 and len({k[0]for k in distinct})==15
    net=policy(ACTOR/"weights.pt","cpu")
    records=[]
    stored=[]
    for n,((task,cmds),sample) in enumerate(sorted(distinct.items())):
        row=bank[task]
        source,views=trace(row,cmds)
        assert source["success"] and source["commands"]==cmds
        conflicts=find_conflicts(cmds,views)
        assert conflicts==sample["conflict_min"]
        shorter,idx=shorten(cmds,views)
        assert (len(idx)<len(cmds))==(conflicts>0)
        new,other=trace(row,shorter)
        same=all(key(v)==key(views[i]) for i,v in zip(idx,other))
        ok=bool(new and new["success"] and same and len(other)==len(idx))
        if ok:assert not find_conflicts(shorter,other)
        x,q=forward(net,views)
        a=torch.tensor(list(map(int,cmds)))
        good=q.argmax(1)==a
        arrays=dict(head=x.numpy(),action=a.numpy(),scores=q.numpy(),chosen=np.array(idx,dtype=np.int64))
        f=OUT/"inputs"/f"{n:03d}.npz"
        f.parent.mkdir(exist_ok=True,parents=True)
        if f.exists():
            with np.load(f,allow_pickle=False)as archived:
                assert all(np.array_equal(archived[k],v)for k,v in arrays.items())
        else:
            tmp=f.with_suffix(".writing.npz")
            np.savez_compressed(tmp,**arrays)
            tmp.replace(f)
        rec=dict(task=task,index=n,original=source,conflict_min=conflicts,commands=shorter,
                 same_inputs=same,replay=new,accepted=ok,archive=digest(f),
                 errors=int((~good).sum()),short_errors=int((~good[idx]).sum())if ok else None)
        course.register(OUT/"records"/f"{n:03d}.json",rec)
        records.append(rec)
        stored.append(digest(OUT/"records"/f"{n:03d}.json"))
        if (n+1)%14==0:print("verified",n+1,flush=True)
    stats={}
    for tag,q in (("original",records),("filtered",[r for r in records if r["conflict_min"]==0]),
                  ("short",[r for r in records if r["accepted"]])):
        alt=tag=="short"
        stats[tag]=dict(n=len(q),tasks=len({v["task"]for v in q}),
            distinct=len({(v["task"],v["commands"] if alt else v["original"]["commands"])for v in q}),
            steps=sum(len(v["commands"])if alt else v["original"]["steps"] for v in q),
            errors=sum(v["short_errors"]if alt else v["errors"]for v in q),
            reward=sum((v["replay"]if alt else v["original"])["actual_return"]for v in q))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),records=stored,groups=stats))
    print(stats)
    verify()


def verify():
    receipt=read(OUT/"result.json")
    assert receipt["registration"]==digest(OUT/"registration.json")
    reg=read(OUT/"registration.json")
    assert reg["driver"]==digest(Path(__file__)) and reg["train"]==digest(FOLDER/"train.json")
    assert reg["actor"]==digest(ACTOR/"weights.pt") and reg["source"]==digest(PROBE/"gaps.json")
    records=[]
    for i,sha in enumerate(receipt["records"]):
        path=OUT/"records"/f"{i:03d}.json"
        assert sha==digest(path)
        v=read(path)
        assert v["index"]==i and v["archive"]==digest(OUT/"inputs"/f"{i:03d}.npz")
        records.append(v)
    assert len(records)==56
    return records


if __name__=="__main__":main()
