"""Verify physical tails, shaping, archive hashes and the exact fixed-budget optimizer samples."""
from collections import Counter
from hashlib import file_digest,sha256
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
BR=HERE.parent
BANK=BR.parent/"E-0020/train-t01/train.jsonl"


def sha(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as file:
        return [json.loads(line) for line in file]


def audit(arm,last):
    assert arm in ("A","R") and sha(BANK)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    names=[row["name"] for row in rows(BANK)]
    order=[names[j] for j in np.random.default_rng(5501).permutation(len(names))]
    n=read(BR/"budget.json")["N"]
    assert 1<=last<=n
    counts=Counter()
    quarters=[Counter() for _ in range(4)]
    rng=np.random.default_rng(5503)
    evidence=sha256()
    max_error=0.
    for u in range(1,last+1):
        quarter=(u-1)//(n//4)
        phase=("RV01" if u==1 else "RV02")+arm
        if arm=="R" and u>=97:
            phase="RV02R1"
        path=BR/"runs"/phase/f"u-{u:04d}"
        m=read(path/"metrics.json")
        for fname,key in (("actor.pt","actor"),("resume.pt","resume"),("indices.json","indices"),("episodes.jsonl","episodes")):
            assert sha(path/fname)==m[key+"_sha256"]
        evidence.update(bytes.fromhex(sha(path/"metrics.json")))
        ep=rows(path/"episodes.jsonl")
        assert len(ep)==16 and m["update"]==u and m["arm"]==arm and m["stage"]==quarter and m["adam_steps"]==8*u
        retained=[]
        batch=Counter()
        for j,row in enumerate(ep):
            i=(u-1)*16+j
            length=row["witness_length"]
            frac=(.875,.625,.375,0)[quarter] if arm=="R" and j%4 else 0
            cut=min(length-1,int(frac*length))
            t=row["steps"]
            boundary=row["boundary"]
            assert row["name"]==order[i] and row["serial"]==i and row["depth"]==frac
            assert cut==len(row["prefix"])==boundary["steps"] and boundary["parity"]==cut%2 and boundary["status"]=="RUNNING"
            assert len(row["moves"])==t==len(row["old_lp"]) and len(row["shaped"])==t and t>=1
            assert t+cut==row["physical_steps"] and row["success"]==(row["status"]=="SUCCESS")
            assert row["retained"]==min(256,t) and np.isfinite(row["old_lp"]).all()
            phi=np.asarray(row["phi"])
            assert len(phi)==t+1 and phi[-1]==0
            expected=.997*phi[1:]-phi[:-1]
            expected[-1]+=row["success"]
            err=float(np.abs(expected-row["shaped"]).max())
            max_error=max(max_error,err)
            assert err<1e-8
            retained.append(np.full(min(256,t),t/min(256,t),dtype=np.float32))
            batch.update(dict(episodes=1,success=row["success"],prefix=cut,tail=t,retained=row["retained"]))
        assert all(m[key]==batch[key] for key in ("success","prefix","tail","retained"))
        probabilities=np.concatenate(retained).astype(float)
        probabilities/=probabilities.sum()
        observed=read(path/"indices.json")
        assert len(observed)==2
        for epoch in observed:
            assert np.array_equal(epoch,rng.choice(len(probabilities),size=512,p=probabilities,replace=True))
        assert m["cpu_cuda_prob"]<5e-5 and m["peak"]<=.6*1024**3
        counts.update(batch)
        quarters[quarter].update(batch)
    return dict(arm=arm,updates=last,expected_updates=n,optimizer_steps=8*last,indices=1024*last,
                totals=dict(counts),quarters=[dict(q) for q in quarters],max_shaping_error=max_error,
                ordered_metrics_sha256=evidence.hexdigest())


if __name__=="__main__":
    arm=sys.argv[1]
    n=int(sys.argv[2]) if len(sys.argv)>2 else read(BR/"budget.json")["N"]
    result=audit(arm,n)
    with (HERE/f"training-{arm}-{n:04}.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(json.dumps(result))
