"""Verify long-arm admission, paired map order/targets and map/offset sampler reproducibility."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

EV=Path(__file__).resolve().parent
RUN=EV.parent/"runs"


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def components():
    plan=read(RUN/"D00/split.json")
    long=plan["long"]
    out={}
    previous=read(RUN/"D02A/timing.json")["seconds"]
    estimate=1.5*(1000/120)*previous+900
    spent=0.
    for tag,names in (("DXL-P",long[:100]),("DXL-A",long[100:])):
        stage=RUN/tag
        gate=read(stage/"scale-gate.json")
        assert abs(gate["estimate"]-estimate)<1e-6 and abs(gate["spent_pilot"]-spent)<1e-6
        assert gate["proceed"] and spent+estimate<=3600 and gate["seconds_until_deadline"]>=estimate+1200
        rr=rows(stage/"rollouts.jsonl")
        assert len(rr)==len(set(names))==len(names) and set(names)=={r["name"] for r in rr}
        assert read(stage/"timing.json")["complete"] and read(stage/"summary.json")["full"]
        counts=0
        for r in rr:
            path=stage/r["name"]
            trace=path/"oracle-trace.npz"
            assert sha(trace)==r["trace_sha"] and r["witness"]["success"]
            with np.load(trace,allow_pickle=False) as z:
                s=z["states"]
                assert s.shape==(r["steps"],15) and np.array_equal(np.array(list(r["moves"]),int),s[:,4])
                costs=s[:,7:]
                legal=(s[:,6,None]&(1<<np.arange(8)))!=0
                eligible=np.flatnonzero(((costs>0)&legal).any(1))
            nw=r["witness"]["steps"]
            k=min(16,nw,len(eligible))
            assert k==r["k"]
            counts+=k
            for side in ("student","witness"):
                h=r[side+"_sha"]
                if not k:
                    assert h is None
                    continue
                arc=path/(side+".npz")
                assert sha(arc)==h
                with np.load(arc,allow_pickle=False) as z:
                    ix=(eligible[np.linspace(0,len(eligible)-1,k,dtype=int)] if side=="student"
                        else np.linspace(0,nw-1,k,dtype=int))
                    assert np.array_equal(z["step"],ix) and (z["m"]&(z["lengths"]>0)).any(1).all()
                    if side=="student":
                        assert np.array_equal(z["lengths"],costs[ix]) and np.array_equal(z["m"],legal[ix])
                    else:
                        opt=z["lengths"][np.arange(k),z["moves"]]
                        assert ((0<opt)&(opt<=nw-ix)).all()
        observed=read(stage/"timing.json")["seconds"]
        out[tag]=dict(maps=len(rr),pairs=counts,seconds=observed,projection=estimate,
                      order_sha256=sha256("\n".join(r["name"] for r in rr).encode()).hexdigest(),
                      rollouts_sha256=sha(stage/"rollouts.jsonl"))
        estimate=1.5*9*observed+900
        spent=observed
    return out


def sampling():
    sizes={t:np.array([r["k"] for r in rows(RUN/t/"rollouts.jsonl") if r["k"]],int)
           for t in ("D01A","D02A","DXL-P","DXL-A")}
    gen=np.random.default_rng(52002)
    modes=(("D01P",1,["D01A"]),("D01T",399,["D01A"]),("D02T",400,["D01A","D02A"]),
           ("DXL-T",1600,list(sizes)))
    per_stage={}
    for phase,steps,tags in modes:
        counts=np.concatenate([sizes[k] for k in tags])
        before=gen.bit_generator.state
        with np.load(RUN/phase/"student-sampling.npz") as a, np.load(RUN/phase/"witness-sampling.npz") as b:
            x=a["ids"]
            assert x.shape==(steps,2,128) and np.array_equal(x,b["ids"])
            for seq in x:
                maps=gen.integers(len(counts),size=128)
                relative=gen.integers(counts[maps])
                assert np.array_equal(seq[0],maps) and np.array_equal(seq[1],relative)
        if phase=="DXL-T":
            other=np.random.default_rng()
            other.bit_generator.state=before
            counts=np.concatenate([sizes[t] for t in ("D01A","D02A")])
            with np.load(RUN/phase/"small-sampling.npz") as small:
                assert small["ids"].shape==(steps,2,128)
                for seq in small["ids"]:
                    maps=other.integers(len(counts),size=128)
                    assert np.array_equal(seq[0],maps) and np.array_equal(seq[1],other.integers(counts[maps]))
        per_stage[phase]=steps
    return per_stage


if __name__=="__main__":
    info=dict(geometry=components(),schedule=sampling())
    with (EV/"extension-audit.json").open("x",encoding="utf-8") as file:
        json.dump(info,file,indent=2)
        file.write("\n")
    print(info)
