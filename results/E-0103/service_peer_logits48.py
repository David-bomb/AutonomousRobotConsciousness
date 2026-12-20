"""Оценки двух независимых доноров на тех же допустимых учебных наблюдениях лидера."""
from pathlib import Path
from collections import Counter
import gzip
import json
import numpy as np
import torch

from service_peers48 import OUT as TRIAL,SOURCE,DONORS
from service_peer_action48 import OUT as ACTION
from service_post48 import rows_of,OUT as POST
from service_start48 import OUT as START
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode

OUT=HERE/"peer-logits48"

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    if (HERE/"verified-target.json").exists():return
    root=read(START/"result.json")
    record=read(ACTION/"result.json")
    assert digest(ACTION/"cases.json.gz")==record["cases"]
    cases=json.loads(gzip.decompress((ACTION/"cases.json.gz").read_bytes()))
    _,rows,tapes,_=rows_of(0)
    initial=read(POST/"0/registration.json")
    assert initial["actor"]==digest(SOURCE/"weights.pt") and initial["train"]==digest(FOLDER/"train.json")
    hashes={f"{i:04d}.npz":digest(POST/"0"/f"{i:04d}.npz") for i in range(0,960,20)}
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),first=digest(START/"result.json"),one=digest(ACTION/"result.json"),
        post=digest(POST/"0/registration.json"),head=hashes,donors={k:digest(f/"weights.pt") for k,f in DONORS.items()},
        design="CPU evaluation on all unique training observations of 144. Reproduce teacher probabilities at the first divergences that led to peer-only wins. Record scores on the entire same state set for a matched train-only transfer, no actions from named evaluation sets."))
    nets={k:policy(p/"weights.pt","cpu")for k,p in DONORS.items()}
    files={}
    counts={k:Counter()for k in nets}
    for start in range(0,960,20):
        if (HERE/"verified-target.json").exists():return
        file=OUT/f"{start:04d}.npz"
        with np.load(POST/"0"/file.name,allow_pickle=False)as data:
            idx=data["index"]
            step=data["step"]
            base=data["action"]
            won=data["won"].astype(bool)
            assert np.array_equal(base,data["q"].argmax(1))
        if not file.exists():
            examples=[]
            for i in range(start,start+20):
                sim=course.CourseRide(rows[i])
                seq=tapes[i]["commands"]
                span=np.flatnonzero(idx==i)
                assert np.array_equal(step[span],np.arange(len(span)))
                for k,loc in enumerate(span):
                    assert int(seq[k])==base[loc]
                    examples.append(encode(sim.view()))
                    assert sim.step(int(seq[k]))[1]==(k+1==len(seq))
            assert len(examples)==len(step)
            outputs={k:[]for k in nets}
            for j in range(0,len(examples),32):
                inputs=batch(examples[j:j+32],"cpu")
                for name,net in nets.items():outputs[name].append(net(*inputs).numpy())
            tmp=file.with_suffix(".tmp.npz")
            np.savez(tmp,**{k:np.concatenate(v)for k,v in outputs.items()})
            tmp.replace(file)
        with np.load(file,allow_pickle=False)as data:
            for name in nets:
                q=data[name]
                assert q.shape==(len(base),8) and np.isfinite(q).all()
                a=q.argmax(1)
                diff=base!=a
                checks=0
                for c in cases:
                    if name not in c["peers"]or not start<=c["i"]<start+20:continue
                    span=np.flatnonzero(idx==c["i"])
                    assert int(np.flatnonzero(diff[span])[0])==c["step"]
                    assert a[span[c["step"]]]==c["action"]
                    checks+=1
                counts[name].update(views=len(base),different=int(diff.sum()),changed_on_wins=int(diff[won].sum()),
                    changed_on_failures=int(diff[~won].sum()),verified=checks,parents=int(len(set(idx[diff]))))
        files[file.name]=digest(file)
        if start%200==0:print(start,{k:dict(v)for k,v in counts.items()},flush=True)
    for k in nets:assert counts[k]["verified"]==record["counts"][k+"_all"]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=files,counts=counts))
    print({k:dict(v)for k,v in counts.items()},flush=True)

if __name__=="__main__":main()
