"""Проверка избыточности исправлений на 143 перенесённых маршрутах исходного train."""
from collections import Counter
import gzip
import itertools
import json
from pathlib import Path
import numpy as np
import torch

from service_path176 import ACTOR,TAG,checked,OUT as SOURCE
from service_post176 import source
from service_leaf_training import policy
from frontier_data import FOLDER
from teacher_fork_probe import choose_many
from protocol import HERE,course,read,digest
from policy_impl import batch,encode

OUT=HERE/"prune176-d4"


def register():
    overlap=read(SOURCE/"overlap.json")
    assert overlap["source"]==digest(SOURCE/"result.json") and overlap["actor"]==digest(ACTOR/"weights.pt")
    assert overlap["code"]==digest(HERE/"service_path176_overlap.py")
    reg=dict(driver=digest(Path(__file__)),actor=overlap["actor"],source=overlap["source"],
        overlap=digest(SOURCE/"overlap.json"),train=digest(FOLDER/"train.json"),
        code={f:digest(HERE/f)for f in ("service_path176.py","service_path176_overlap.py","teacher_fork_probe.py",
            "service_post176.py","service_leaf_training.py")},
        design="Only 143 native greedy train losses that have no first-action rescue and do have an inverse D4 success. "
        "Starting at the true initial state, replace the frozen action only on exact public observations with "
        "known disagreements in the selected successful tape. Run every single and pair of such corrections. "
        "Also test full set and remove one at a time if still above two. Prefer fewer actual corrections, "
        "then higher return, then shorter tape. All rides physically executed, no changes to policy inputs, "
        "rewards, or evaluation. No guarantee of global minimality for sets of three or more.")
    course.register(OUT/"registration.json",reg)


def views(row,tape):
    env=course.CourseRide(row)
    result=[]
    for j,c in enumerate(tape["commands"]):
        result.append(env.view())
        assert env.step(int(c))[1]==(j+1==tape["steps"])
    assert env.record()==tape
    return result


def search(net,row,base,item):
    record=item["ride"]
    vs=views(row,record)
    cache={}
    choose_many(net,vs,cache)
    ids=[j for j,(v,c) in enumerate(zip(vs,record["commands"],strict=True)) if cache[v]!=int(c)]
    assert ids==item["selected"]["mismatch"]
    targets={vs[j]:(j,int(record["commands"][j]))for j in ids}
    assert len(targets)==len(ids)
    tested={}
    def run(subset):
        key=tuple(sorted(subset))
        if key in tested:return tested[key]
        active={vs[j] for j in key}
        sim=course.CourseRide(row)
        used=[]
        while True:
            view=sim.view()
            if view in active:
                j,action=targets[view]
                used.append(j)
            else:
                choose_many(net,[view],cache)
                action=cache[view]
            if sim.step(action)[1]:break
        ride=sim.record()
        if ride["success"]:assert len(set(used))==len(used)
        t=dict(chosen=list(key),used=used,ride=ride)
        tested[key]=t
        return t
    def rank(t):
        return len(t["used"]),-t["ride"]["actual_return"],t["ride"]["steps"],t["ride"]["commands"],len(t["chosen"]),t["chosen"]
    assert run([])["ride"]==base and not base["success"]
    assert run(ids)["ride"]==record
    for n in (1,2):
        for subset in itertools.combinations(ids,n):run(subset)
    best=min((t for t in tested.values()if t["ride"]["success"]),key=rank)
    while len(best["used"])>2:
        current=best["used"]
        smaller=[run(k for k in current if k!=j)for j in current]
        eligible=[t for t in smaller if t["ride"]["success"]]
        if not eligible:break
        best=min(eligible,key=rank)
    best=run(best["used"])
    assert best["ride"]["success"] and best["used"] and best["used"]!=[0]
    return dict(index=item["index"],task=item["task"],fit=item["fit"],initial=ids,selected=best,
        trials=list(tested.values()))


def capture(net,row,result):
    tape=result["selected"]["ride"]
    vs=views(row,tape)
    features=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,args:features.append(args[0].clone()))
    try:
        q=torch.cat([net(*batch([encode(v)for v in vs[k:k+32]],"cpu"))for k in range(0,len(vs),32)])
    finally:
        hook.remove()
    x=torch.cat(features)
    a=torch.tensor(list(map(int,tape["commands"])))
    diff=a!=q.argmax(1)
    assert int(diff.sum())==len(result["selected"]["used"]) and (len(vs)==len(set(vs)))
    assert not (int(diff.sum())==1 and bool(diff[0]))
    return dict(head=x.numpy(),action=a.numpy(),change=diff.numpy(),step=np.arange(len(a)),q=q.numpy(),
        index=np.full(len(a),result["index"],dtype=np.int64))


def stats(rows):
    c=Counter()
    hist=Counter()
    for rec in rows:
        k=len(rec["initial"])
        n=len(rec["used"])
        assert 1<=n<=k
        c.update(tasks=1,old=k,new=n,reduced=int(n<k),one=int(n==1),two=int(n==2),three_plus=int(n>=3),
            old_steps=rec["old_steps"],new_steps=rec["ride"]["steps"],trials=rec["trials"],commands=rec["commands"],
            single=rec["single"],pairs=rec["pairs"],first=int(0 in rec["used"]))
        hist[n]+=1
    return dict(counts=c,histogram={str(k):n for k,n in sorted(hist.items())})


def checked_bank():
    result=read(OUT/"result.json")
    reg=read(OUT/"registration.json")
    assert result["registration"]==digest(OUT/"registration.json") and reg["driver"]==digest(Path(__file__))
    assert reg["actor"]==digest(ACTOR/"weights.pt") and reg["train"]==digest(FOLDER/"train.json")
    assert reg["source"]==digest(SOURCE/"result.json") and reg["overlap"]==digest(SOURCE/"overlap.json")
    assert all(v==digest(HERE/k)for k,v in reg["code"].items())
    assert result["examples"]==digest(OUT/"selected.json") and result["features"]==digest(OUT/"features.npz")
    assert all(v==digest(OUT/k)for k,v in result["files"].items())
    selected=read(OUT/"selected.json")["records"]
    with np.load(OUT/"features.npz",allow_pickle=False)as data:
        z={k:torch.from_numpy(data[k])for k in data.files}
    assert torch.equal(z["q"].argmax(1)!=z["action"],z["change"])
    assert stats(selected)==result["stats"]["all"]
    assert int(z["change"].sum())==result["stats"]["all"]["counts"]["new"]
    return selected,z


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    register()
    if (OUT/"result.json").exists():
        checked_bank()
        return
    records,_=checked()
    rows,tapes=source(TAG)
    cache=read(SOURCE/"overlap.json")
    old={x["index"]:x for x in cache["records"]}
    net=policy(ACTOR/"weights.pt","cpu").requires_grad_(False)
    hashes={}
    selected=[]
    features=[]
    for rec in records:
        if rec["native_first_ok"]:continue
        if (HERE/"verified-target.json").exists():return
        i=rec["index"]
        f=OUT/f"{i:04d}.json.gz"
        if not f.exists():
            answer=search(net,rows[i],tapes[i],rec)
            tmp=f.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(answer,separators=(",",":")).encode(),compresslevel=3,mtime=0))
            tmp.replace(f)
        hashes[f.name]=digest(f)
        answer=json.loads(gzip.decompress(f.read_bytes()))
        assert i==answer["index"] and answer["task"]==rows[i]["task_id"] and answer["fit"]==(i%5!=0)
        first=answer["initial"]
        tests={tuple(t["chosen"]):t for t in answer["trials"]}
        assert tests[()]["ride"]==tapes[i] and tests[tuple(first)]["ride"]==rec["ride"]
        assert all(t in tests for n in (1,2)for t in itertools.combinations(first,n))
        if old[i]["measured"]:assert bool(tests[(first[0],)]["ride"]["success"])==old[i]["old_action_wins"]
        best=answer["selected"]
        assert best==tests[tuple(best["chosen"])] and best["ride"]["success"]
        assert min(len(t["used"]) for t in tests.values() if t["ride"]["success"])==len(best["used"])
        selected.append(dict(index=i,fit=answer["fit"],initial=first,old_steps=rec["ride"]["steps"],
            old_parent=old[i]["old_parent"],used=best["used"],ride=best["ride"],trials=len(tests),
            commands=sum(t["ride"]["steps"] for t in tests.values()),single=len(first),pairs=len(first)*(len(first)-1)//2))
        features.append(capture(net,rows[i],answer))
        if len(selected)%25==0:print("verified",len(selected),flush=True)
    assert len(selected)==143 and len({z["index"] for z in selected})==143
    course.register(OUT/"selected.json",dict(records=selected))
    f=OUT/"features.npz"
    arrays={k:np.concatenate([z[k]for z in features])for k in features[0]}
    if not f.exists():
        tmp=OUT/"writing.npz"
        np.savez(tmp,**arrays)
        tmp.replace(f)
    with np.load(f,allow_pickle=False)as data:
        assert all(np.array_equal(v,data[k]) for k,v in arrays.items())
    summary={name:stats([z for z in selected if include(z)])for name,include in (
        ("all",lambda r:True),("fit",lambda r:r["fit"]),("new",lambda r:not r["old_parent"]),
        ("new_fit",lambda r:r["fit"] and not r["old_parent"]))}
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=hashes,
        examples=digest(OUT/"selected.json"),features=digest(f),stats=summary))
    checked_bank()
    print(summary["all"],summary["new"])


if __name__=="__main__":
    main()
