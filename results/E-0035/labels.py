"""Recover exact address-specific physical labels only from registered T00."""
import hashlib
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse.csgraph import dijkstra
from common import *

def one(task):
    i,c,out=task
    sample=DATA/f"case-{i:04}.npz";rng=np.random.default_rng(35001+i)
    with np.load(sample) as data:
        boards=data["boards"];masks=data["mask"];real=data["real"];readings=data["readings"]
    full=env_for(c).level.grid
    graph=known_graph(np.array([list(r) for r in full])!="#")
    store={};info=[];tested=0;worst=0.;control=False;fresh=False
    for j in np.linspace(0,len(boards)-1,min(4,len(boards)),dtype=int):
        snap=Snapshot(boards[j]);w=snap.w
        xy=real[j];p=int(xy[1])*w+int(xy[0])
        candidates=np.flatnonzero(masks[j].ravel());assert p in candidates
        other=np.setdiff1d(candidates,p)
        centers=np.r_[p,rng.choice(other,min(7,len(other)),replace=False)].astype(np.int32)
        readings_here=readings.reshape((2,-1))[:,centers].T.astype(np.float32)
        ks=[0]+[int(rng.choice(np.flatnonzero(snap.kinds==k))) for k in (1,2) if (snap.kinds==k).any()]
        for k in ks:
            pair,pre,tie,mask=snap.query(k,centers,readings_here)
            if not control:
                changed=readings_here[::-1].copy()+11
                arr=snap.query(k,centers[::-1].copy(),changed)
                assert np.array_equal(pair,arr[0]) and np.array_equal(pre[::-1],arr[1])
                control=True
                if i%100==0:
                    fresh_arr=Snapshot(boards[j]).query(k,centers,changed)
                    assert np.array_equal(pair,fresh_arr[0]) and np.array_equal(pre,fresh_arr[1]);fresh=True
            t=int(snap.targets[k]);true=dijkstra(graph,indices=t,unweighted=True)
            src=np.r_[snap.front,t];exact=true[src];truth=true[centers]
            assert np.isfinite(exact).all() and np.isfinite(truth).all()
            distance=(pre[:,0,:]+exact[None,:]).min(1)
            err=np.abs(truth-distance);worst=max(worst,float(err.max()))
            if err.any():raise ValueError((c["name"],j,int(k),float(err.max())))
            neighbor=centers[:,None]+(OFFSETS[:,1]*w+OFFSETS[:,0])[None,:]
            correct=mask&(true[neighbor.clip(0,len(true)-1)]==truth[:,None]-1)
            assert np.all(correct.any(1)|(centers==t))
            bits=np.sum(correct*(1<<np.arange(8))[None,:],1).astype(np.uint8)
            valid=(centers!=t)&mask.any(1)
            if not valid.any():continue
            if (pre[(pre<INF)]>=30000).any():raise ValueError("unrepresentable training prefix")
            ix=len(info);arrs=(pair,np.minimum(pre[valid],30000).astype(np.int16),tie[valid].astype(np.float16),
                              mask[valid],bits[valid],exact.astype(np.int16),(centers==p)[valid])
            for n,a in zip("pdtmyxr",arrs):store[f"{ix}{n}"]=a
            info.append(dict(snapshot=int(j),target=t,kind=int(snap.kinds[k]),centers=centers[valid].tolist()))
            tested+=len(truth)
    dest=out/f"panel-{i:04}.npz";np.savez_compressed(dest,**store)
    return dict(name=c["name"],i=i,groups=info,checked=tested,max_identity_error=worst,
                isolated=control,fresh=fresh,source_sha=sha(sample),sha=sha(dest))

def run(out,pool):
    sp=split();source={c["name"]:c for c in bank(TRAIN)};ids=sp["cases"];held=set(sp["held"])
    assert len(set(ids))==len(ids)==1000 and len(held)==100 and held<=set(ids)
    index=[]
    with (out/"panels.jsonl").open("x",encoding="utf-8") as f:
        for row in pool.map(one,[(i,source[n],out) for i,n in enumerate(ids)],chunksize=2):
            f.write(json.dumps(row)+"\n");f.flush()
            index.append(dict(i=row["i"],n=len(row["groups"]),held=row["name"] in held,sha=row["sha"]))
    save(out/"index.json",index)
    print("prepared",sum(r["n"] for r in index),"target panels",flush=True)
