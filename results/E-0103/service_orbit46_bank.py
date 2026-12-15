"""Сопоставить развилки на одном и том же префиксе при разных ориентациях учебной карты."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_orbit46 import OUT as TRIAL,SOURCE,MAPS
from service_head46_bank import OUT as BANK
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from service_leaf_training import policy

OUT=HERE/"orbit46-bank"

def load():
    src=read(BANK/"result.json")
    assert digest(BANK/"registration.json")==src["registration"] and digest(BANK/"data.npz")==src["data"]
    assert read(BANK/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    with np.load(BANK/"data.npz",allow_pickle=False) as data:
        return {k:data[k] for k in data.files}

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(TRIAL/"result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(TRIAL/"registration.json")==base["registration"] and read(TRIAL/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),head=digest(BANK/"result.json"),
        design="On each originally losing train episode locate the earliest disagreement with transferred successful episodes at the exact same prefix. One row per native state and parent. Keep best physical return per action at that point. Also mark cases where exact greedy continuation was previously measured. No inference-time rotation, lookup or override."))
    data=load()
    index={(i,j):k for k,(i,j) in enumerate(zip(data["index"],data["step"]))}
    assert len(index)==42440
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    by_name={v["task_id"]:i for i,v in enumerate(rows)}
    votes=np.zeros((len(index),8),np.int64)
    values=np.zeros_like(votes,dtype=np.float32)
    counts=Counter()
    for file,h in base["files"].items():
        f=TRIAL/file
        assert digest(f)==h
        for tid,t in read(f).items():
            i=by_name[tid]
            rec=t["records"][0]
            assert rec["name"]==rows[i]["name"] and bool(rec["success"])==bool(data["won"][index[i,0]])
            if rec["success"] or not t["success"]:continue
            for g,win in t["success"].items():
                alt=win["record"]
                j=win["first"]
                assert alt["commands"][:j]==rec["commands"][:j] and alt["success"] and alt["name"]==rec["name"]
                a=int(alt["commands"][j])
                assert MAPS[int(g)][a]==int(t["records"][int(g)]["commands"][j])
                if (i,j) not in index:
                    counts["later_than_first_cycle"]+=1
                    continue
                k=index[i,j]
                assert data["action"][k]==int(rec["commands"][j])!=a
                votes[k,a]+=1
                values[k,a]=max(values[k,a],alt["actual_return"])
    mask=values.max(1)>0
    known=data["sources"].any(1)
    confirmed=((data["rewards"]>0)&(values>0)).any(1)
    net=policy(actor,"cpu")
    q=net.head(torch.tensor(data["head"])).numpy()
    assert np.array_equal(q.argmax(1),data["action"])
    assert np.all(data["won"][mask]==0) and np.all(votes.sum(1)<8)
    margin=q.max(1)-np.where(values>0,q,-1.e8).max(1)
    for k,m in (("all",mask),("new",mask&~known),("verified",confirmed),("start",mask&(data["step"]==0)),("later",mask&(data["step"]>0)),
                ("agreement",mask&(votes.max(1)>=2))):
        counts[k]=dict(views=int(m.sum()),maps=len(set(data["index"][m])),median=float(np.median(margin[m])) if m.any() else None,
                       low_gap=int((margin[m]<.125).sum()))
    assert not (confirmed&~mask).any()
    path=OUT/"data.npz"
    if not path.exists():
        tmp=path.with_suffix(".tmp.npz")
        np.savez(tmp,votes=votes,values=values)
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as d:
        assert np.array_equal(votes,d["votes"]) and np.array_equal(values,d["values"])
    course.register(OUT/"result.json",dict(data=digest(path),registration=digest(OUT/"registration.json"),counts=counts))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
