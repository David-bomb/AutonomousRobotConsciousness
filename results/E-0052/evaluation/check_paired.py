"""Recompute paired sampling, legal teacher targets, early losses and the supervised pilot."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/"runs"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def record(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def check_group(stage):
    d=RUN/stage
    data=lines(d/"rollouts.jsonl")
    split=record(RUN/"D00/split.json")
    assert {r["name"] for r in data}==set(split[{"D01A":"one","D02A":"two"}[stage]])
    assert len(data)==120
    pairs=zero=lost=blocked=steps=0
    for r in data:
        p=d/r["name"]
        trace=p/"oracle-trace.npz"
        assert digest(trace)==r["trace_sha"]
        with np.load(trace,allow_pickle=False) as z:
            s=z["states"]
        n=len(s)
        assert n==r["steps"] and s.shape==(n,15)
        moves=np.array(list(r["moves"]),dtype=int)
        assert np.array_equal(moves,s[:,4])
        masks=(s[:,6,None]&(1<<np.arange(8)))!=0
        assert masks[np.arange(n),moves].all()
        raw=s[:,7:]
        live=(raw>0)&masks
        physically_alive=(raw>0).any(1)
        choices=raw[np.arange(n),moves]
        fatal=np.flatnonzero(physically_alive&(choices<0))
        loss=int(fatal[0]) if len(fatal) else None
        assert loss==r["fatal"] and bool(r["early_fatal"])==(loss is not None and loss<20)
        assert not np.any(~physically_alive[:-1]&physically_alive[1:])
        if loss is not None:
            assert np.all(~physically_alive[loss+1:])
            assert r["fatal_blocked_only"]==bool(not live[loss].any())
        assert np.array_equal(s[:,5].astype(bool),np.r_[True,physically_alive[:-1]])
        eligible=np.flatnonzero(live.any(1))
        wn=r["witness"]["steps"]
        assert r["witness"]["status"]=="SUCCESS" and r["witness"]["success"]
        k=min(16,len(eligible),wn)
        assert k==r["k"] and len(eligible)==r["student_eligible"] and wn==r["witness_eligible"]
        for side in ("student","witness"):
            if not k:
                assert r[side+"_sha"] is None
                continue
            src=p/(side+".npz")
            assert digest(src)==r[side+"_sha"]
            selection=eligible[np.linspace(0,len(eligible)-1,k,dtype=int)] if side=="student" else np.linspace(0,wn-1,k,dtype=int)
            with np.load(src,allow_pickle=False) as z:
                assert np.array_equal(z["step"],selection) and z["view_key"].shape==(k,32)
                assert (z["m"]&(z["lengths"]>0)).any(1).all()
                if side=="student":
                    assert np.array_equal(z["lengths"],raw[selection]) and np.array_equal(z["m"],masks[selection])
                else:
                    q=z["lengths"][np.arange(k),z["moves"]]
                    assert ((q>0)&(q<=wn-selection)).all()
        pairs+=k
        zero+=k==0
        steps+=n
        lost+=r["early_fatal"]
        blocked+=r["blocked_only"]
    return dict(maps=len(data),examples_per_arm=pairs,zero_pairs=zero,student_steps=steps,
                first_fatal_by_command_20=lost,live_only_with_collision=blocked,rollouts_sha256=digest(d/"rollouts.jsonl"))


def check_pilot():
    d=RUN/"D01P"
    ids=[]
    result={}
    for side in ("student","witness"):
        e=record(d/(side+"-delta.json"))
        with np.load(d/(side+"-sampling.npz"),allow_pickle=False) as z:
            ids.append(z["ids"].copy())
        with np.load(d/(side+"-panel.npz"),allow_pickle=False) as z:
            before,after=z["before"],z["after"]
            assert before.shape==after.shape==(128,8)
            assert np.allclose(before.sum(1),1) and np.allclose(after.sum(1),1)
            shift=float(np.max(np.abs(before-after)))
            flips=int(np.sum(before.argmax(1)!=after.argmax(1)))
            assert e["probability"]==shift and e["flips"]==flips
            assert min(shift,e["weight"],e["gradient"])>0 and e["peak_reserved"]<=.45*2**30
            result[side]=dict(probability_delta=shift,flips=flips,weight_delta=e["weight"],gradient=e["gradient"],
                              reserved=e["peak_reserved"],panel_sha256=digest(d/(side+"-panel.npz")))
    assert ids[0].shape==ids[1].shape==(1,2,128) and np.array_equal(ids[0],ids[1])
    return result


if __name__=="__main__":
    stage=sys.argv[1]
    r=check_pilot() if stage=="D01P" else check_group(stage)
    with (HERE/(stage+"-audit.json")).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(r,f,indent=2)
        f.write("\n")
    print(r)
