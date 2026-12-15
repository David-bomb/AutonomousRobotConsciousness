"""Сколько решений придётся исправить в успешных учебных лентах из других ориентаций."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from service_start176_d4 import ACTOR,TAG,N,OUT as SOURCE,verified
from service_post176 import source
from service_orbit46 import MAPS,project
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode

OUT=HERE/"path176-d4"


def register():
    timing=read(SOURCE/"transfer.json")
    assert timing["source"]==digest(SOURCE/"result.json")
    assert timing["code"]==digest(HERE/"service_start176_transfer.py")
    reg=dict(driver=digest(Path(__file__)),actor=digest(ACTOR/"weights.pt"),source=timing["source"],
        observations=digest(SOURCE/"transfer.json"),train=digest(FOLDER/"train.json"),
        code={f:digest(HERE/f)for f in ("service_start176_d4.py","service_start176_transfer.py",
            "service_post176.py","service_orbit46.py","service_leaf_training.py")},
        selection="Count distinct successful training tapes projected to native from every D4 orientation of "
        "each native greedy failure. Replay every transferred tape and recompute native public observations "
        "throughout, including after any disagreement. Exclude command conflicts on identical views. Select "
        "minimum number of disagreements, summed logit deficit, greater measured return, shorter length, "
        "lexicographic commands. Separate native first-rescuable from only elsewhere. Parent index % 5 == 0 "
        "diagnostic only. The minimum over these witnessed tapes is not a global optimum.")
    course.register(OUT/"registration.json",reg)


def analyze(net,row,index,group,first_ok):
    choices={}
    for g,v in enumerate(group):
        for a,tape in enumerate(v["rides"]):
            if not tape["success"]:continue
            rec=project(row,tape,g)
            commands=rec["commands"]
            assert MAPS[g][int(commands[0])]==a
            t=choices.setdefault(commands,dict(ride=rec,origins=[]))
            assert t["ride"]==rec
            t["origins"].append([g,a,int(v["greedy"]==a)])
    if not choices:return None
    ids={}
    tapes={}
    for commands,history in choices.items():
        sim=course.CourseRide(row)
        labels={}
        path=[]
        conflict=False
        for j,c in enumerate(commands):
            view=sim.view()
            a=int(c)
            if labels.setdefault(view,a)!=a:conflict=True
            path.append(ids.setdefault(view,len(ids)))
            assert sim.step(a)[1]==(j+1==len(commands))
        assert sim.record()==history["ride"]
        tapes[commands]=(path,conflict)
    observations=[encode(v)for v in ids]
    x=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,args:x.append(args[0].clone()))
    try:
        q=torch.cat([net(*batch(observations[k:k+32],"cpu")) for k in range(0,len(ids),32)])
    finally:
        hook.remove()
    x=torch.cat(x)
    actual=q.argmax(1)
    assert len(x)==len(ids)
    outcomes=[]
    for commands,w in choices.items():
        path,conflict=tapes[commands]
        target=torch.tensor(list(map(int,commands)))
        d=q[path].max(1).values-q[path,target]
        shift=torch.where(target!=actual[path])[0].tolist()
        assert shift and d.min()>=0 and int(target[0])==int(w["ride"]["commands"][0])
        if any(g==0 for g,a,current in w["origins"]):
            assert first_ok and shift==[0]
        if not first_ok:assert any(k>0 for k in shift)
        outcomes.append(dict(commands=commands,origins=w["origins"],mismatch=shift,conflict=conflict,
            gap=float(d.double().sum()),reward=w["ride"]["actual_return"]))
    eligible=[t for t in outcomes if not t["conflict"]]
    result=dict(index=index,task=row["task_id"],fit=index%5!=0,native_first_ok=bool(first_ok),alternatives=outcomes)
    if not eligible:return result,None
    chosen=min(eligible,key=lambda v:(len(v["mismatch"]),v["gap"],-v["reward"],len(v["commands"]),v["commands"]))
    path=tapes[chosen["commands"]][0]
    result["selected"]=chosen
    result["ride"]=choices[chosen["commands"]]["ride"]
    target=torch.tensor(list(map(int,chosen["commands"])))
    count=len(path)
    return result,dict(head=x[path].numpy(),q=q[path].numpy(),action=target.numpy(),
        change=(actual[path]!=target).numpy(),step=np.arange(count),index=np.full(count,index,dtype=np.int64))


def summarize(records):
    items={}
    for label,subset in (("all",records),("native",[r for r in records if r["native_first_ok"]]),
            ("elsewhere",[r for r in records if not r["native_first_ok"]]),
            ("fit_elsewhere",[r for r in records if not r["native_first_ok"] and r["fit"]])):
        count=Counter()
        freq=Counter()
        for row in subset:
            branches=row["alternatives"]
            count.update(parents=1,distinct=len(branches),projected=sum(len(t["origins"])for t in branches),
                conflicting=sum(t["conflict"]for t in branches))
            if "selected" not in row:
                count["excluded"]+=1
                continue
            t=row["selected"]
            diff=t["mismatch"]
            freq[len(diff)]+=1
            single=any(a["mismatch"]==[0]for a in branches if not a["conflict"])
            assert single==row["native_first_ok"]
            count.update(steps=len(t["commands"]),mismatches=len(diff),selected=1,first=int(0 in diff),
                first_only=int(diff==[0]),later_only=int(0 not in diff),
                both=int(0 in diff and len(diff)>1),one_later=int(len(diff)==1 and 0 not in diff))
        items[label]=dict(counts=count,histogram={str(k):freq[k]for k in sorted(freq)})
    return items


def checked():
    result=read(OUT/"result.json")
    reg=read(OUT/"registration.json")
    assert result["registration"]==digest(OUT/"registration.json") and reg["driver"]==digest(Path(__file__))
    assert reg["actor"]==digest(ACTOR/"weights.pt") and reg["source"]==digest(SOURCE/"result.json")
    assert reg["train"]==digest(FOLDER/"train.json") and reg["observations"]==digest(SOURCE/"transfer.json")
    assert all(digest(HERE/k)==h for k,h in reg["code"].items())
    assert result["records"]==digest(OUT/"paths.json") and result["features"]==digest(OUT/"features.npz")
    rec=read(OUT/"paths.json")["records"]
    with np.load(OUT/"features.npz",allow_pickle=False) as t:
        values={k:torch.from_numpy(t[k])for k in t.files}
    assert torch.equal(values["q"].argmax(1)!=values["action"],values["change"])
    assert result["stats"]==summarize(rec)
    assert int(values["change"].sum())==result["stats"]["all"]["counts"]["mismatches"]
    return rec,values


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    register()
    if (OUT/"result.json").exists():
        checked()
        return
    rows,tapes=source(TAG)
    net=policy(ACTOR/"weights.pt","cpu").requires_grad_(False)
    _,_,_,r=verified()
    records=[]
    features=[]
    for i in range(0,960,N):
        if (HERE/"verified-target.json").exists():return
        file=SOURCE/f"{i:04d}.json.gz"
        part=json.loads(gzip.decompress(file.read_bytes()))
        for j in range(N):
            idx=i+j
            if tapes[idx]["success"]:continue
            group=part[8*j:8*j+8]
            assert len(group)==8
            assert group[0]["rides"][group[0]["greedy"]]==tapes[idx]
            first=bool((r[8*idx]>0).any())
            entry=analyze(net,rows[idx],idx,group,first)
            if not entry:continue
            item,pack=entry
            records.append(item)
            if pack is not None:features.append(pack)
        if i%160==0:print(i,len(records),flush=True)
    stats=summarize(records)
    assert stats["all"]["counts"]["parents"]==249 and stats["elsewhere"]["counts"]["parents"]==143
    assert stats["native"]["counts"]["parents"]==106
    arrays={k:np.concatenate([x[k]for x in features])for k in features[0]}
    assert len(arrays["head"])==stats["all"]["counts"]["steps"]
    course.register(OUT/"paths.json",dict(records=records))
    f=OUT/"features.npz"
    if not f.exists():
        tmp=OUT/"writing.npz"
        np.savez(tmp,**arrays)
        tmp.replace(f)
    with np.load(f,allow_pickle=False)as data:
        assert all(np.array_equal(v,data[k]) for k,v in arrays.items())
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
        records=digest(OUT/"paths.json"),features=digest(f),stats=stats))
    checked()
    print(stats["elsewhere"],stats["all"],flush=True)


if __name__=="__main__":
    main()
