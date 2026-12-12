"""Одинаковые наблюдения, различные команды и расхождение собственной поездки с записью."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import numpy as np
import torch

from protocol import HERE, course, digest, read
import remaining_native_training as exp
from remaining_behavior import OUT as TRIPS
from train_policy_drift import network

OUT=HERE/"remaining-commands"


def inventory(meta,selected):
    hashes=defaultdict(Counter)
    refs={}
    within=Counter()
    for i,rec in enumerate(meta["shards"]):
        source=exp.OUT/"shards"/f"{i:03d}.npz"
        assert digest(source)==rec["sha"] and all(n==1 for n in rec["per_parent"])
        with np.load(source,allow_pickle=False)as arc:
            arrays={k:arc[k] for k in ("packed_grid","geometry","local","action")}
        offset=0
        for tid,n in zip(rec["ids"],rec["lengths"],strict=True):
            for ori in range(8):
                sub={k:v[offset:offset+n]for k,v in arrays.items()}
                offset+=n
                keys=[]
                for g,p,l,a in zip(*sub.values(),strict=True):
                    h=sha256(g.tobytes()+p.tobytes()+l.tobytes()).digest()
                    hashes[h][int(a)]+=1
                    keys.append(h)
                if ori==0:
                    conflict=len(set(zip(keys,sub["action"])))>len(set(keys))
                    within[tid]=int(conflict)
                    if tid in selected:refs[tid]=(sub,keys)
        assert offset==rec["states"]
    conflicting={k for k,v in hashes.items()if len(v)>1}
    out=dict(steps=sum(sum(v.values())for v in hashes.values()),states=len(hashes),
        conflicting_keys=len(conflicting),affected_rows=sum(sum(hashes[k].values())for k in conflicting),
        min_errors=sum(sum(v.values())-max(v.values())for v in hashes.values()),
        native_within_maps=sum(within.values()),by_parent={tid:dict(internal=within[tid],
            any_conflict=bool(set(keys)&conflicting))for tid,(_,keys)in refs.items()})
    assert len(within)==725 and len(refs)==44 and out["steps"]==330896
    return out,refs


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    source=read(TRIPS/"result.json")
    assert digest(TRIPS/"registration.json")==source["registration"]
    pairs=read(TRIPS/"registration.json")["pairs"]
    meta=read(exp.OUT/"data.json")
    assert digest(exp.OUT/"data.json")==read(exp.OUT/"check.json")["data"]
    spec=dict(code=digest(Path(__file__)),bank=digest(exp.OUT/"data.json"),free=digest(TRIPS/"result.json"),
        design="Hash all three exact encoded public input tensors for every training command, all orientations. "
        "Count deterministic label contradictions and direct choice accuracy along the 44 recorded native "
        "winning traces. Verify first divergent action against previous independent free rides.")
    course.register(OUT/"registration.json",spec)
    inventory_data,refs=inventory(meta,{p[k]for p in pairs for k in ("new","old")})
    course.register(OUT/"inventory.json",inventory_data)
    print({k:v for k,v in inventory_data.items()if k!="by_parent"},flush=True)
    ref={"source":exp.PARENT}
    for b in exp.trainer.STEPS:
        for arm in exp.ARMS:ref[f"{arm}-{b}"]=exp.OUT/arm/"models/warm"/str(b)
    scores={}
    for label,path in ref.items():
        if (HERE/"verified-target.json").exists():return
        weight=path/"weights.pt"
        assert digest(weight)==source["scores"][label]["weights"]
        actor=network(weight)
        scores[label]={}
        for group in ("new","old"):
            file=TRIPS/label/(group+".json")
            assert digest(file)==source["scores"][label][group]["tape"]
            details=[]
            for rec,p in zip(read(file),pairs,strict=True):
                tid=p[group]
                sub,keys=refs[tid]
                packed=sub["packed_grid"]
                grid=np.empty((len(keys),64,64),np.uint8)
                grid[:,:,::2]=packed&15
                grid[:,:,1::2]=packed>>4
                args=[torch.tensor(grid),torch.tensor(sub["geometry"],dtype=torch.long),torch.tensor(sub["local"])]
                pred=torch.cat([actor(*(v[j:j+32] for v in args)).argmax(1)for j in range(0,len(keys),32)]).numpy()
                wrong=np.flatnonzero(pred!=sub["action"])
                first=int(wrong[0]) if len(wrong) else len(keys)
                commands="".join(map(str,sub["action"].tolist()))
                actual=rec["commands"]
                assert all(a==b for a,b in zip(commands[:first],actual[:first],strict=True))
                if first<len(keys):
                    assert int(actual[first])==int(pred[first]) and actual[first]!=commands[first]
                else: assert commands==actual and rec["success"]
                details.append(dict(task=tid,steps=len(keys),incorrect=len(wrong),prefix=first,
                    matched_all=not len(wrong),finished=rec["success"],pred="".join(map(str,pred.tolist()))))
            course.register(OUT/label/(group+".json"),details)
            z=dict(steps=sum(d["steps"]for d in details),incorrect=sum(d["incorrect"]for d in details),
                   exact=sum(d["matched_all"]for d in details),first_error_at_start=sum(d["prefix"]==0 for d in details),
                   median_prefix=median(d["prefix"]for d in details),wins=sum(d["finished"]for d in details))
            scores[label][group]=z
        print(label,scores[label]["new"],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
             inventory=digest(OUT/"inventory.json"),scores=scores))


if __name__=="__main__":
    main()
