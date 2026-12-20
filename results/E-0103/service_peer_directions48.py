"""Влияние ориентации при одной общей команде донора в начале поездки. Только train."""
from pathlib import Path
from collections import Counter
import gzip
import json
import numpy as np
import torch

from service_peers48 import OUT as TRIAL,SOURCE,DONORS
from service_peer_action48 import OUT as ACTION
from service_post48 import rows_of
from service_start48 import OUT as START
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode,MOVES
from rotation_probe import action_map
OUT=HERE/"peer-directions48"

def hist(y):
    return {m.name:int(np.sum(y==j)) for j,m in enumerate(MOVES)}

def summarize(q,pre,r,inv):
    raw=q.argmax(1)
    true=pre.argmax(1)
    i=np.arange(len(q))
    old=r[i,true]>0
    new=r[i,raw]>0
    delta=q-pre
    delta-=delta.mean(1,keepdims=True)
    mask=raw!=true
    return dict(n=len(i),same=int((~mask).sum()),old=int(old.sum()),new=int(new.sum()),extra=int((new&~old).sum()),
            lost=int((old&~new).sum()),old_action=hist(true),new_action=hist(raw),
            change=hist(raw[mask]),change_native=hist(inv[i,raw][mask]),
            extra_action=hist(raw[new&~old]),lost_action=hist(raw[old&~new]),
            extra_native=hist(inv[i,raw][new&~old]),mean_shift=delta.mean(0).tolist(),sd_shift=delta.std(0).tolist())

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    src=read(ACTION/"result.json")
    assert digest(ACTION/"cases.json.gz")==src["cases"]
    rec=json.loads(gzip.decompress((ACTION/"cases.json.gz").read_bytes()))
    assert len(rec)==src["counts"]["unique"]
    sel=[x for x in rec if x["record"]["success"]]
    won=hist(np.array([x["action"]for x in sel]))
    assert len(sel)==43 and won["NORTH"]+won["WEST"]==34
    root=read(START/"result.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),first=digest(START/"result.json"),one=digest(ACTION/"result.json"),
        donors={k:digest(f/"weights.pt") for k,f in DONORS.items()},
        design="CPU, no weight changes. Score identical 3840 public train starting views with 144 and both phase 103 donors. Use measured 144 continuation for each model's first command. Report positive and negative changes by orientation, directions in actor and native frame, mean logit shift after subtracting action mean."))
    results={}
    for name,p in DONORS.items():
        dest=OUT/f"{name}.npz"
        if not dest.exists():
            net=policy(p/"weights.pt","cpu")
            values=Counter()
            parts=[]
            for g in range(4):
                if (HERE/"verified-target.json").exists():return
                _,rows,tapes,first=rows_of(g)
                scores=[]
                teacher=[]
                inv=[]
                reward=[]
                for j in range(0,960,8):
                    fn=START/f"{j:04d}.json.npz"
                    assert digest(fn)==root["files"][fn.name]
                    with np.load(fn,allow_pickle=False)as data:
                        teacher.append(data["q"][g::4])
                        reward.append(data["r"][g::4])
                for j in range(0,960,32):
                    obs=[encode(course.CourseRide(row).view())for row in rows[j:j+32]]
                    scores.append(net(*batch(obs,"cpu")).numpy())
                q=np.concatenate(scores)
                pre=np.concatenate(teacher)
                r=np.concatenate(reward)
                inverse=np.tile(np.argsort(action_map(g,False)),(960,1))
                assert q.shape==pre.shape==r.shape==inverse.shape==(960,8)
                assert np.array_equal(pre.argmax(1),[v["greedy"] for v in first])
                assert np.array_equal(r,np.array([[t["actual_return"]for t in v["rides"]]for v in first],dtype=np.float32))
                if not g:
                    data=[]
                    for j in range(0,960,20):
                        f=TRIAL/name/f"{j:04d}.json.gz"
                        assert digest(f)==read(TRIAL/"result.json")["files"][f.relative_to(TRIAL).as_posix()]
                        data.extend(json.loads(gzip.decompress(f.read_bytes())))
                    assert np.array_equal(q.argmax(1),[int(v["commands"][0])for v in data])
                parts.append(dict(q=q,pre=pre,r=r,inv=inverse))
            tmp=dest.with_suffix(".tmp.npz")
            np.savez(tmp,**{k:np.stack([v[k]for v in parts])for k in parts[0]})
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False)as data:parts={k:data[k]for k in data.files}
        entry=dict(data=digest(dest),orientations=[summarize(**{k:v[g]for k,v in parts.items()}) for g in range(4)],
            total=summarize(**{k:v.reshape(-1,8)for k,v in parts.items()}))
        results[name]=entry
        print(name,entry["total"],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),prior=won,donors=results))
if __name__=="__main__":main()
