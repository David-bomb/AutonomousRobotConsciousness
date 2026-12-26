"""Replay all eight symmetries from training records. Rebuild historical, then full-coverage strict banks."""
import argparse
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from core107 import (H,D,G,F,N,Q,MARK,ZIP,engine,verify,digest,sha,bind,save,read,check,select,pinned,pack,SPLIT)

def goals():
    pool=read(pinned(F/"achieved-goals/train.json"))
    meta=read(pinned(Q/"data-registration.json"))
    src=pinned(F/"runs/grpo-g4-grpo-s95002-family-fixed-r2/groups.jsonl")
    check(digest(src)==meta["source"],"Source prefix")
    tape=[json.loads(line) for line in src.read_bytes().splitlines()]
    chosen={}
    total=0
    with zipfile.ZipFile(pinned(G/"assess-inputs.zip")) as z:
        prefix="results/E-0103/return-pretraining/"
        data=z.read(prefix+"data.json")
        check(sha(data)==meta["prior_replay"],"Positive receipts")
        targets=set(meta["tasks"])
        for i,v in enumerate(json.loads(data)["shards"]):
            raw=z.read(prefix+f"shards/{i:02}.json")
            check(sha(raw)==v["manifest"],"Receipt digest")
            for tid,parent,g,j,n,status,reward in json.loads(raw)["rides"]:
                if tid not in targets or status!="SUCCESS":continue
                total+=1
                item=(n,g,j,parent,reward)
                if tid not in chosen or item[:3]<chosen[tid][:3]:chosen[tid]=item
    check(sorted(chosen)==meta["tasks"] and total==meta["wins"],"Historic task set")
    best={}
    for tid,(n,g,j,parent,reward) in chosen.items():
        check(tape[g-1]["task"]==parent,"Wrong task")
        best[tid]=dict(parent=parent,commands=tape[g-1]["rides"][j]["commands"][:n],actual_return=reward)
    return pool,best

def inputs(key,native):
    extra=key.startswith("goal")
    old=key.endswith("old")
    if old:
        if extra:pool,best=goals()
        else:best=read(pinned(F/"native-exposure/success-inventory.json"))["best"]
    else:
        folder=G/"material/confirmed"
        proof=read(pinned(folder/"impact.json"))["equal_groups_achieved"]
        check(proof["groups"]==[2660,4641] and proof["covered"]==960 and proof["first_quartet_order_identical"],"Coverage")
        if extra:
            f=pinned(folder/"groups-relabeled.json")
            check(digest(f)==proof["goals_digest"],"New goals")
            source=read(f)
            pool,best=source["bank"],source["best"]
        else:
            f=pinned(folder/"groups-native.json")
            check(digest(f)==proof["native_digest"],"New native")
            best=read(f)
    if extra:
        maps={r["task_id"]:r for v in pool.values() for r in v}
        check(set(maps)==set(best),"Goal keys")
    else:maps=native
    return maps,best

def rebuild(key,course,policy,transformed,action_map,shape,native,exclude):
    maps,best=inputs(key,native)
    ids=sorted(best)
    is_goal=key.startswith("goal")
    old=key.endswith("old")
    origin=Q if is_goal else N
    chunk=32 if is_goal else 16
    out=H/"banks"/key
    old_meta=read(pinned(origin/"data.json"))["shards"] if old else None
    tags=("packed_grid" if is_goal else "grids","geometry","local","action","orientation","task" if is_goal else "parent","reward")
    types=(np.uint8,np.int16,np.float32,np.uint8,np.uint8,np.int16,np.float32)
    rows=[]
    for tid in ids:
        parent=best[tid]["parent"] if is_goal else tid
        x=maps[tid]
        base=native[parent]
        check("train" in x["name"] and x["family"]==base["family"] and base["geometry"] not in exclude,"Train only")
        check(x["fuel"]==base["fuel"] and x["health"]==base["health"],"Changed scenario")
        rows.append([tid,parent,x["family"]])
    layout=bind(out/"ids.json",rows)
    shards=[]
    for offset in range(0,len(ids),chunk):
        part=offset//chunk
        subset=ids[offset:offset+chunk]
        file=out/f"{part:02}.npz"
        receipt=file.with_suffix(".json")
        if receipt.is_file():
            rec=read(receipt)
            check(rec["file"]==digest(file) and rec["ids"]==subset and rec["driver"]==digest(Path(__file__)),"Resume shard")
            shards.append(rec)
            continue
        data={k:[] for k in tags}
        for idx,tid in enumerate(subset,offset):
            row=maps[tid]
            rec=best[tid]
            original=native[rows[idx][1]]
            commands=rec["commands"]
            for ori in range(8):
                refl,turns=divmod(ori,4)
                variant=transformed(row,turns,bool(refl))
                check(shape(variant["grid"])==original["geometry"],"Transformed geometry")
                mapping=action_map(turns,bool(refl))
                env=course.CourseRide(variant)
                for t,m in enumerate(commands,1):
                    cells,geo,local=policy.encode(env.view())
                    grid=np.zeros((policy.SIDE,policy.SIDE),dtype=np.uint8)
                    grid[:cells.shape[0],:cells.shape[1]]=cells
                    if is_goal:grid=grid[:,::2]|(grid[:,1::2]<<4)
                    action=mapping[int(m)]
                    for k,v in zip(tags,(grid,geo,local,action,ori,idx,rec["actual_return"]),strict=True):
                        data[k].append(v)
                    check(bool(env.step(action)[1])==(t==len(commands)),"Episode length")
                record=env.record()
                check(record["status"]=="SUCCESS" and record["actual_return"]==rec["actual_return"],"Reward mismatch")
                if not is_goal:
                    check(all(record[k]==rec[k] for k in ("shortest","steps","repairs","refuels","bumps")),"Native record")
        arrays={k:np.asarray(data[k],dtype=dt) for k,dt in zip(tags,types,strict=True)}
        n=len(arrays["action"])
        check(n==8*sum(len(best[t]["commands"]) for t in subset),"Volume")
        buf=io.BytesIO()
        np.savez_compressed(buf,**arrays)
        artifact=buf.getvalue()
        match=None
        if old:
            p=pinned(origin/"data"/file.name)
            check(old_meta[part]["ids"]==subset and old_meta[part]["sha"]==digest(p),"Original manifest")
            with np.load(p,allow_pickle=False) as z:
                check(z.files==list(tags),"Keys or order")
                for k,v in arrays.items():
                    orig=z[k]
                    check(orig.dtype==v.dtype and orig.shape==v.shape and orig.tobytes()==v.tobytes(),f"{key} {part} {k} mismatch")
            match=digest(p)==sha(artifact)
        rec=dict(file=save(file,artifact),ids=subset,states=n,driver=digest(Path(__file__)),
                 columns=len(arrays),original_npz_equal=match)
        bind(receipt,rec)
        shards.append(rec)
        if part%10==0:print(key,part,flush=True)
    total=sum(v["states"] for v in shards)
    spec=dict(key=key,dataset="train",archive=MARK,layout=layout,shards=shards,rows=total,source_steps=total//8,
              tasks=len(ids),parents=len({r[1] for r in rows}),orientations=8,rides=len(ids)*8,
              families=len({r[2] for r in rows}),all_historical_arrays_exact=old if old else None,
              byte_identical_shards=sum(v["original_npz_equal"] is True for v in shards))
    bind(out/"manifest.json",spec)
    print(key,len(ids),total,spec["byte_identical_shards"],flush=True)
    return {k:v for k,v in spec.items() if k!="shards"}|{"sha":digest(out/"manifest.json")}

def main():
    check(verify()["archive"]==ZIP,"Archive check")
    torch,course,policy=engine()
    from maze.interface import Move
    import sys
    sys.path.insert(0,str(pinned(SPLIT.parents[1]/"audit/audit_splits.py").parent))
    from audit_splits import shape
    transformed,action_map=select(pinned(F/"rotation_probe.py").read_text("utf8"),["transformed","action_map"],dict(Move=Move))
    native={x["task_id"]:x for x in read(pinned(F/"family-frontier/train.json"))["native"]}
    check(len(native)==960,"Missing maps")
    excluded={shape(json.loads(l)["grid"]) for l in pinned(SPLIT).read_bytes().splitlines()}
    data={}
    for key in ("native-old","native-new","goal-old","goal-new"):
        data[key]=rebuild(key,course,policy,transformed,action_map,shape,native,excluded)
    check([d["tasks"] for d in data.values()]==[428,413,1865,1933],"Unexpected sizes")
    bind(H/"packed.json",dict(code=digest(Path(__file__)),support=digest(H/"core107.py"),archive=MARK,
        only_training=True,excluded_dev=digest(SPLIT),selection="E-0106 equal groups, coverage 960/960",banks=data))

if __name__=="__main__":main()
