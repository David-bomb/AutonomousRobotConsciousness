"""Q01c on the original 100 held T00 geometries, one real sensor pair per query."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
import torch
from common import HERE, ROOT, RUNS, TRAIN, Z, append, bank, environment, sha, write
from maze.grid import wave
from policy_impl import Field, Quantiles


def init_worker():
    global network
    torch.set_num_threads(1)
    network=Quantiles().eval()
    network.load_state_dict(torch.load(RUNS/"Q01t/frozen.pt",map_location="cpu",weights_only=True))


def measure(job):
    i,row=job
    env=environment(row)
    true={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
    path=Z/f"case-{i:04}.npz"
    results=[]
    with np.load(path) as sample:
        for b,(x,y) in zip(sample["boards"],sample["real"]):
            field=Field(b,network);p=int(y)*b.shape[1]+int(x)
            raw=sample["readings"][:,y,x]
            readings=tuple(None if a<0 else int(a) for a in raw)
            w,pred=field.posterior(p,readings,True)
            absent,_=field.posterior(p,(None,None),True)
            uniform=np.full(5,.2)
            if not np.allclose(absent,uniform,atol=1e-12):
                raise ValueError("absent sensors changed the rank")
            actual=true[(int(x),int(y))]
            mean=float(pred[0]@uniform)
            matched=float(pred[0]@w) if w is not None else None
            results.append(dict(x=int(x),y=int(y),readings=readings,truth=actual,uniform=mean,
                                conditioned=matched,weights=w.tolist() if w is not None else None,missing=int(sum(r is None for r in readings))))
    valid=[r for r in results if r["conditioned"] is not None]
    return dict(name=row["name"],family=row["family"],source=sha(path),fallback=len(results)-len(valid),
                uniform=float(np.mean([abs(r["truth"]-r["uniform"]) for r in valid])) if valid else None,
                learned=float(np.mean([abs(r["truth"]-r["conditioned"]) for r in valid])) if valid else None,queries=results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("Q01c","Q01c2"))
    tag=parser.parse_args().tag
    out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    source=json.loads((Z/"split.json").read_text(encoding="utf-8"))
    split=json.loads((RUNS/"Q01d/split.json").read_text(encoding="utf-8"))
    held=set(split["held"])
    if held!=set(source["held"]) or len(held)!=100:raise ValueError("wrong held set")
    maps={r["name"]:r for r in bank(TRAIN)}
    jobs=[(i,maps[n]) for i,n in enumerate(source["cases"]) if n in held]
    if tag=="Q01c2":
        init_worker()
        rows=[]
        for job in jobs:
            row=measure(job)
            append(out/"per-map.jsonl",row)
            rows.append(row)
    else:
        with ProcessPoolExecutor(max_workers=3,initializer=init_worker) as pool:
            rows=list(pool.map(measure,jobs,chunksize=1))
        for r in rows:append(out/"per-map.jsonl",r)
    supported=[r for r in rows if r["learned"] is not None]
    diffs=np.array([r["learned"]-r["uniform"] for r in supported])
    write(out/"result.json",dict(maps=len(rows),supported_maps=len(supported),fallback=sum(r["fallback"] for r in rows),
          queries=sum(len(r["queries"]) for r in rows),uniform=float(np.mean([r["uniform"] for r in supported])),
          conditioned=float(np.mean([r["learned"] for r in supported])),
          improved=int((diffs< -1e-6).sum()),worsened=int((diffs>1e-6).sum()),equal=int((np.abs(diffs)<=1e-6).sum()),
          quantiles_sha=sha(RUNS/"Q01t/frozen.pt")))


if __name__=="__main__":
    main()
