"""Посчитать отклики 128 нейронов на реально встреченных уникальных окнах учебного банка."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_entry46 import SOURCE as LEADER,OUT as ENTRY
RUNS=ENTRY/'native'
from service_stuck_profile import degrees
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode

OUT=HERE/"head46"

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=LEADER/"weights.pt"
    base=read(RUNS/"result.json")
    assert read(ENTRY/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"result.json"),design="Count activations of 128 hidden units on each unique full view from 960 actual native training greedy episodes of 46. Verify cached inputs reproduce logits. No use of private resources."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    net=network(actor)
    inputs=[]
    net.head[0].register_forward_pre_hook(lambda module,x:inputs.append(x[0].clone()))
    frequency=np.zeros((4,128),np.int64)
    effect=np.zeros_like(frequency,dtype=np.float64)
    totals=np.zeros(4,np.int64)
    hashes={}
    for start in range(0,len(rows),32):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.npz"
        part=rows[start:start+32]
        if not path.exists():
            features=[]
            truth=[]
            outcomes=[]
            indices=[]
            steps=[]
            for n,row in enumerate(part):
                rec=original[row["name"]]
                ride=course.CourseRide(row)
                seen=set()
                for j,c in enumerate(rec["commands"]):
                    v=ride.view()
                    if v in seen:break
                    seen.add(v)
                    features.append(encode(v))
                    truth.append(int(c))
                    outcomes.append(rec["success"])
                    indices.append(start+n)
                    steps.append(j)
                    assert ride.step(int(c))[1]==(j+1==len(rec["commands"]))
                else:assert ride.record()==rec
            inputs.clear()
            q=torch.cat([net(*batch(features[i:i+32],"cpu")) for i in range(0,len(features),32)])
            assert q.argmax(1).tolist()==truth
            h=torch.cat(inputs)
            inputs.clear()
            check=net.head(h)
            inputs.clear()
            assert h.shape==(len(features),627) and torch.allclose(check,q,atol=1.e-5)
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,head=h.numpy(),q=q.numpy(),action=np.array(truth),won=np.array(outcomes),index=np.array(indices),step=np.array(steps))
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            h=net.head[0](torch.tensor(z["head"])).relu().numpy()
            inputs.clear()
            w=net.head[2].weight.detach()
            amplitude=(w.amax(0)-w.amin(0)).numpy()
            assert len(z["step"])==len(h) and int((z["step"]==0).sum())==len(part)
            for i,mask in enumerate((np.ones(len(h),bool),z["step"]==0,z["won"]>0,z["won"]==0)):
                totals[i]+=int(mask.sum())
                frequency[i]+=(h[mask]>0).sum(0)
                effect[i]+=(h[mask]*amplitude).sum(0,dtype=np.float64)
        if start%160==0:print(start,totals,flush=True)
    stats={}
    for i,k in enumerate(("all","start","wins","failures")):
        stats[k]=dict(n=int(totals[i]),hits=frequency[i].tolist(),impact=(effect[i]/totals[i]).tolist(),
                      inactive=int((frequency[i]==0).sum()),below_one_percent=int((frequency[i]<totals[i]*.01).sum()))
        print(k,int(totals[i]),stats[k]["inactive"],stats[k]["below_one_percent"],sorted(stats[k]["impact"])[:12],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),stats=stats,files=hashes))

if __name__=="__main__":main()
