"""Отличить ошибки на записанных входах от расхождений в свободном управлении."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
import numpy as np
import torch

from protocol import HERE, course, digest, read
from reverse_native_behavior import OUT as FREE, ARM, source, exp
from train_policy_drift import network

OUT=HERE/"reverse-native-commands"


def extract(meta):
    rows={}
    for i,rec in enumerate(meta["shards"]):
        f=exp.OUT/"shards"/f"{i:03d}.npz"
        assert digest(f)==rec["sha"] and all(n==1 for n in rec["per_parent"])
        with np.load(f,allow_pickle=False)as data:
            g,geo,local,act=(data[k]for k in ("packed_grid","geometry","local","action"))
        offset=0
        for tid,n in zip(rec["ids"],rec["lengths"],strict=True):
            sl=slice(offset,offset+n)
            offset+=8*n
            keys=[sha256(a.tobytes()+b.tobytes()+c.tobytes()).digest()for a,b,c in zip(g[sl],geo[sl],local[sl],strict=True)]
            conflict=len(set(zip(keys,act[sl])))>len(set(keys))
            canvas=np.empty((n,64,64),np.uint8)
            canvas[:,:,::2]=g[sl]&15
            canvas[:,:,1::2]=g[sl]>>4
            rows[tid]=((torch.tensor(canvas),torch.tensor(geo[sl],dtype=torch.long),torch.tensor(local[sl])),act[sl],conflict)
        assert offset==len(g)==rec["states"]
    assert len(rows)==46 and sum(len(y) for x,y,z in rows.values())==meta["counts"]["states"]//8
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    scores=read(FREE/"result.json")["scores"]
    cfg=read(exp.OUT/"training-registration.json")
    assert cfg["new"]==digest(exp.OUT/"data.json")
    index=read(exp.OUT/"data.json")
    spec=dict(code=digest(Path(__file__)),bank=cfg["new"],tapes=digest(FREE/"result.json"),cuts=[512,8192],
              design="Audit 46 original training tapes in original orientation only. Score exact input "
              "contradictions, greedy choice on archived states and first difference from independent episodes.")
    course.register(OUT/"registration.json",spec)
    records=extract(index)
    nets={"source":exp.base.PARENT}
    for b in spec["cuts"]:
        for arm in ARM:nets[f"{arm}-{b}"]=source(arm)/"models/warm"/str(b)
    result={}
    for k,path in nets.items():
        if (HERE/"verified-target.json").exists():return
        weight=path/"weights.pt"
        assert digest(weight)==scores[k]["weights"]
        actor=network(weight)
        result[k]={}
        for tag in ("direct","inverse"):
            f=FREE/k/(tag+".json")
            assert digest(f)==scores[k][tag]["tape"]
            data=[]
            for tid,rec in zip(index[tag],read(f),strict=True):
                inputs,targets,conflict=records[tid]
                pred=torch.cat([actor(*(v[j:j+32] for v in inputs)).argmax(1)for j in range(0,len(targets),32)]).numpy()
                wrong=np.flatnonzero(pred!=targets)
                assert len(wrong)>0 and rec["success"]==0
                t=int(wrong[0])
                assert rec["commands"][:t+1]=="".join(map(str,pred[:t+1].tolist()))
                data.append(dict(task=tid,steps=len(targets),conflict=conflict,incorrect=len(wrong),prefix=t,
                                  actions="".join(map(str,pred.tolist()))))
            course.register(OUT/k/(tag+".json"),data)
            result[k][tag]=dict(steps=sum(x["steps"] for x in data),incorrect=sum(x["incorrect"] for x in data),
                conflicts=sum(x["conflict"]for x in data),start=sum(x["prefix"]==0 for x in data),
                median_prefix=median(x["prefix"]for x in data))
        print(k,result[k]["inverse"],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=result))


if __name__=="__main__":
    main()
