"""Объединение только учебных префиксов с известным фактическим исходом восьми продолжений."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_entry46 import OUT as ENTRY,SOURCE as LEADER
from service_trap46 import OUT as TRAP
from service_fork46 import OUT as FORK
from service_head46 import OUT as HEAD
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from service_leaf_training import policy

OUT=HERE/"head-bank46"
SOURCES={"entry":ENTRY,"fork":FORK,"trap":TRAP}

def build():
    torch.set_num_threads(1)
    actor=LEADER/"weights.pt"
    base=read(HEAD/"result.json")
    assert read(HEAD/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(HEAD/"result.json"),sources={k:digest(f/"result.json") for k,f in SOURCES.items()},
        design="Deduplicate actual prefix by training task and step. If multiple probes provide the same prefix, require equality of all eight complete episodes. Match to cached head input for each unique leader view. Exclude all holdouts and non-training rows. No selection by dev outcomes."))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    ids={row["task_id"]:j for j,row in enumerate(rows)}
    idx={}
    offs=0
    data={k:[] for k in ("head","won","action","q","index","step")}
    for file,h in base["files"].items():
        assert digest(HEAD/file)==h
        with np.load(HEAD/file,allow_pickle=False) as z:
            for k in data:data[k].append(z[k])
            for i,j in zip(z["index"],z["step"],strict=True):
                key=(int(i),int(j))
                assert key not in idx
                idx[key]=offs
                offs+=1
    assert len(idx)==42440
    z={k:np.concatenate(v) for k,v in data.items()}
    f=np.zeros((offs,3),bool)
    rewards=np.zeros((offs,8),np.float32)
    seen={}
    groups={}
    for col,(kind,root) in enumerate(SOURCES.items()):
        assert read(root/"registration.json")["actor"]==digest(actor)
        src=read(root/"result.json")
        assert src["registration"]==digest(root/"registration.json")
        n=0
        for file,h in src["files"].items():
            assert digest(root/file)==h
            records=read(root/file)
            records=[dict(y,task=tid) for tid,y in records.items()] if kind=="entry" else list(records.values())
            for item in records:
                i=ids[item["task"]]
                j=item["step"]
                k=idx[i,j]
                assert not f[k,col]
                f[k,col]=True
                g=item["greedy"]
                tapes=item["rides"]
                assert len(tapes)==8 and z["action"][k]==g and z["won"][k]==tapes[g]["success"]
                prefix=tapes[g]["commands"][:j]
                assert all(t["name"]==rows[i]["name"] and t["commands"].startswith(prefix+str(a)) and
                           (.85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.) for a,t in enumerate(tapes))
                if k in seen:assert tapes==seen[k]
                seen[k]=tapes
                rewards[k]=[t["actual_return"] for t in tapes]
                n+=1
        groups[kind]=n
    avail=f.any(1)
    assert int(avail.sum())==len(seen)
    assert np.all((rewards[avail,z["action"][avail]]>0)==z["won"][avail])
    rescue=(z["won"]==0)&(rewards.max(1)>0)
    assert int(rescue.sum())>0
    z.update(sources=f,rewards=rewards,rescue=rescue)
    net=policy(actor,"cpu")
    with torch.inference_mode():
        pred=net.head(torch.tensor(z["head"]))
        assert np.allclose(pred.numpy(),z["q"],atol=1.e-5) and np.array_equal(pred.argmax(1).numpy(),z["action"])
    dest=OUT/"data.npz"
    if not dest.exists():
        tmp=OUT/"building.npz"
        np.savez(tmp,**z)
        tmp.replace(dest)
    with np.load(dest,allow_pickle=False) as v:
        assert all(np.array_equal(z[k],v[k]) for k in z)
    counts=dict(inputs=offs,probes=groups,unique=int(avail.sum()),shared=sum(groups.values())-int(avail.sum()),
                positive_states=int(z["won"].sum()),rescued=int(rescue.sum()),parents=int(len(set(z["index"][rescue]))),
                entry=int((rescue&f[:,0]).sum()),fork=int((rescue&f[:,1]).sum()),trap=int((rescue&f[:,2]).sum()))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),data=digest(dest),counts=counts))
    print(counts,flush=True)

if __name__=="__main__":build()
