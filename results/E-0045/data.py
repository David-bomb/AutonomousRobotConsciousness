"""T01 witness snapshots for whole-segment and marginal road labels."""
from collections import defaultdict
import hashlib
import json

from common import (TRAIN, SPLIT, TRACES, MOVES, BlindView, bank, environment, start,
                    verify, write, append, sha)
from segments import graph
import numpy as np


def main():
    out=start("Z01D2",dict(seed=45001,fit=600,tune=100,held=150,epochs=[0,"1/3","2/3"]))
    verify(SPLIT)
    split=json.loads(SPLIT.read_bytes())
    maps={r["name"]:r for r in bank(TRAIN)}
    witness={r["name"]:r["moves"] for r in bank(TRACES) if r["mode"]=="witness"}
    groups=defaultdict(list)
    for name in split["trace_fit"]+split["trace_held"]:
        groups[(maps[name]["family"],name in split["trace_held"])].append(name)
    partition=defaultdict(list)
    for (family,held),names in sorted(groups.items()):
        names.sort(key=lambda s:hashlib.sha256(("45001/"+s).encode()).hexdigest())
        if held:
            partition["held"]+=names[:15]
        else:
            partition["fit"]+=names[:60]
            partition["tune"]+=names[60:70]
    assert [len(partition[k]) for k in ("fit","tune","held")]==[600,100,150]
    assert len(set(sum(partition.values(),[])))==850
    write(out/"split.json",partition)
    rng=np.random.default_rng(45001)
    counts={}
    for group in ("fit","tune","held"):
        arrays=defaultdict(list)
        for idx,name in enumerate(partition[group]):
            row=maps[name]
            env=environment(row)
            trace=witness[name]
            length=min(60,len(trace)-1)
            times=sorted({0,length//3,2*length//3})
            for t in range(times[-1]+1):
                if t in times:
                    assert env.status.name=="RUNNING"
                    v=BlindView.observe(env.view)
                    g=graph(v,rng=rng)
                    ft,s,e,a,n,req,centres,need,ctx,support=g
                    oracle=np.r_[np.frombuffer("".join(row["grid"]).encode("ascii"),np.uint8)!=ord("#"),True]
                    labels=oracle[req]
                    assert (need.any(1)).all()
                    append(out/"snapshots.jsonl",dict(name=name,group=group,step=t,prefix=trace[:t],
                        view_sha=hashlib.sha256(repr(v).encode()).hexdigest(),rows=len(s)))
                    for key,value in dict(x=ft[req].astype(np.float16),need=need,cell=labels,
                             ctx=ctx.astype(np.float32),y=labels.all(1),map=np.full(len(s),idx,np.int16),
                             n=n.astype(np.int8),support=support,s=s,e=e,a=a.astype(np.int8),
                             t=np.full(len(s),t,np.uint8)).items():
                        arrays[key].append(value)
                if t<times[-1]:
                    env.step(MOVES[int(trace[t])])
        packed={k:np.concatenate(v) for k,v in arrays.items()}
        np.savez_compressed(out/(group+".npz"),**packed)
        counts[group]=dict(maps=len(partition[group]),segments=len(packed["y"]),
                           sha=sha(out/(group+".npz")))
    write(out/"result.json",counts)
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    main()
