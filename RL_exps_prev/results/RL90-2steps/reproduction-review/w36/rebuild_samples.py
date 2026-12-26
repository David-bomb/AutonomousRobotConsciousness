"""Rebuild every W36 training state, overlapping parent-independent walks with W9 training."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

from prepare import DIPLOM, ORIGINAL, OUT, RUN, WIT, sha, write
from w36_runtime import BRANCH, BRANCH_OUT, ROOT

KEYS=("im","sc","perm","x","m","d","near","common")
BASE=OUT/"sample-build"
TARGET=OUT/"rebuilt-parent/samples"
SIZES={"fit":7000,"validation":400}


def jobs():
    return [(split,off) for split,n in SIZES.items() for off in range(0,n,50)]


def init(part):
    global data, banks, np, write_original, stage
    import numpy
    import torch
    np=numpy
    torch.set_num_threads(1)
    stage=part
    deployment=OUT/"historical-parent/root" if part=="independent" else ROOT
    path=deployment/"results/RL90-2steps/witness/specific-stations"
    sys.path[:0]=[str(path),str(ORIGINAL)]
    import station_policy
    import witness_data
    import station_banks
    data=witness_data
    write_original=station_banks.put
    assert data.pol.DIP.resolve()==deployment.resolve() and Path(station_policy.__file__).resolve().parent==path.resolve()
    if part=="independent":
        def reject(*args):
            raise AssertionError("Independent trajectory attempted to call W9")
        from functools import lru_cache
        data.pol.reference=lru_cache(1)(reject)
    else:
        assert BRANCH=="rebuilt-parent"
        assert sha(data.pol.BASE/"seal.json")==json.loads((BRANCH_OUT/"runtime-inputs.json").read_bytes())["seal"]
    banks={k:station_banks.rows(k) for k in SIZES}
    assert all(len(banks[k])==n for k,n in SIZES.items())


def collect(job):
    split,off=job
    folder=BASE/stage
    dest=folder/f"{split}-{off:04}.npz"
    meta=dest.with_suffix(".json")
    if meta.exists():
        assert sha(dest)==json.loads(meta.read_bytes())["sha256"]
        return
    ids=[i for i in range(off,off+50) if (i%7==0)==(stage=="dependent")]
    bag={k:[] for k in KEYS}
    maps=[data.collect_map(i,banks[split][i],bag,split) for i in ids]
    assert all(any(w["mode"]==4 for w in m["routes"])==(stage=="dependent") for m in maps)
    partial=dest.with_suffix(".partial")
    with partial.open("wb") as f:
        np.savez_compressed(f,**{k:np.asarray(v) for k,v in bag.items()})
    partial.replace(dest)
    write_original(meta,dict(ids=ids,maps=maps,states=len(bag["m"]),sha256=sha(dest)))


def build(part,workers):
    cfg=json.loads((WIT/"source-provenance.json").read_bytes())["files"]
    expected=cfg["results/E-0016/sequence/spatial/large.jsonl"]
    assert sha(DIPLOM/"results/E-0016/sequence/spatial/large.jsonl")==expected
    folder=BASE/part
    folder.mkdir(exist_ok=True,parents=True)
    deployment=OUT/"historical-parent/root" if part=="independent" else ROOT
    local=deployment/"results/RL90-2steps"
    files={k:sha(p) for k,p in {
          "collector":ORIGINAL/"witness_data.py","features":local/"witness/specific-stations/station_policy.py",
          "geometry_features":local/"margins/arrival-margin/margin_view.dll",
          "labels":local/"margins/arrival-margin/margin_teacher.dll",
          "physics":deployment/"maze/environment.py","generator":DIPLOM/"results/ARC-dot/source/ARC-stress-100/make_hard_maps.py",
          "reference":local/"wave9/seal.json","spatial":local/"survey/spatial.pt"}.items()}
    if part=="independent":
        files.pop("reference");files.pop("spatial")
    write(folder/"registration.json",dict(part=part,inputs=files,source_maps=expected,indices="index % 7 == 0" if part=="dependent" else "index % 7 != 0"))
    with ProcessPoolExecutor(workers,initializer=init,initargs=(part,)) as pool:
        for i,_ in enumerate(pool.map(collect,jobs()),1):
            if i%20==0 or i==148:print(part,i,148,flush=True)


def by_index(meta,arrays):
    count=0
    for i,m in zip(meta["ids"],meta["maps"],strict=True):
        stop=count+m["states"]
        yield i,(m,{k:v[count:stop] for k,v in arrays.items()})
        count=stop
    assert count==meta["states"]==len(arrays["m"])


def check_independent():
    import numpy as np
    totals=Counter()
    for split,off in jobs():
        name=f"{split}-{off:04}.npz"
        new=BASE/"independent"/name
        old=ORIGINAL/"samples"/name
        info=json.loads(new.with_suffix(".json").read_bytes())
        archived=json.loads(old.with_suffix(".json").read_bytes())
        assert sha(new)==info["sha256"] and sha(old)==archived["sha256"]
        archived["ids"]=list(range(off,off+50))
        with np.load(new) as a,np.load(old) as b:
            independent=dict(by_index(info,{k:a[k] for k in KEYS}))
            previous=dict(by_index(archived,{k:b[k] for k in KEYS}))
        for i,(m,x) in independent.items():
            ref,v=previous[i]
            assert m==ref and all(np.array_equal(x[k],v[k]) for k in KEYS),(split,i)
            totals[split+"_maps"]+=1
            totals[split+"_states"]+=m["states"]
    assert totals["fit_maps"]+totals["validation_maps"]==6342
    write(BASE/"independent-comparison.json",dict(counts=dict(totals),fields=KEYS,all_metadata_and_arrays_equal=True))
    print(dict(totals),flush=True)


def join():
    import numpy as np
    sys.path.insert(0,str(ORIGINAL))
    from station_banks import put
    TARGET.mkdir(exist_ok=True,parents=True)
    folders=[BASE/n for n in ("independent","dependent")]
    registrations=[json.loads((f/"registration.json").read_bytes()) for f in folders]
    assert all(registrations[1]["inputs"][k]==h for k,h in registrations[0]["inputs"].items())
    counts=Counter();changed=[];shards=[]
    for split,off in jobs():
        filename=f"{split}-{off:04}.npz"
        lookup={}
        for f in folders:
            meta=json.loads((f/filename).with_suffix(".json").read_bytes())
            assert sha(f/filename)==meta["sha256"]
            with np.load(f/filename) as z:
                lookup.update(by_index(meta,{k:z[k] for k in KEYS}))
        ids=list(range(off,off+50))
        assert sorted(lookup)==ids
        cases=[lookup[i][0] for i in ids]
        full={k:np.concatenate([lookup[i][1][k] for i in ids]) for k in KEYS}
        dest=TARGET/filename
        if not dest.exists():
            part=dest.with_suffix(".partial")
            with part.open("wb") as fh:np.savez_compressed(fh,**full)
            part.rename(dest)
        with np.load(dest) as z:
            assert all(np.array_equal(full[k],z[k]) for k in KEYS)
        item=dict(shard=filename,sha256=sha(dest),maps=cases,states=len(full["m"]))
        put(dest.with_suffix(".json"),item)
        old=json.loads((ORIGINAL/"samples"/filename).with_suffix(".json").read_bytes())
        with np.load(ORIGINAL/"samples"/filename) as z:
            prev=dict(by_index(dict(ids=ids,maps=old["maps"],states=old["states"]),{k:z[k] for k in KEYS}))
        for i in ids:
            m,x=lookup[i];ref,v=prev[i]
            assert m["geometry"]==ref["geometry"]
            diff=[k for k in KEYS if not np.array_equal(x[k],v[k])]
            mode4=i%7==0
            counts["maps"]+=1;counts["dependent_maps"]+=mode4
            counts["same_inputs"]+=not diff;counts["same_metadata"]+=m==ref
            counts["new_states_"+split]+=m["states"];counts["old_states_"+split]+=ref["states"]
            if diff or m!=ref:
                assert mode4,(filename,i,diff)
                changed.append(dict(split=split,index=i,geometry=m["geometry"],fields=diff,old=ref["routes"],new=m["routes"]))
        shards.append(dict(shard=filename,sha256=item["sha256"],old_sha256=old["sha256"],states=item["states"]))
    counts["exact_archived_shards"]=sum(r["sha256"]==r["old_sha256"] for r in shards)
    write(BRANCH_OUT/"sample-comparison.json",dict(counts=dict(counts),changes=changed,shards=shards,registration=registrations))
    print(dict(counts),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=["independent","dependent","join","check-independent"])
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if args.part=="check-independent":
        check_independent()
    elif args.part=="join":
        assert BRANCH=="rebuilt-parent"
        join()
    else:
        build(args.part,args.workers)
