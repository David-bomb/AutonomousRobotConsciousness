"""Восстановить наблюдения 1050 полных учебных заездов, где помогла ровно одна замена."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_single46 import OUT as TRIAL,SOURCE,CACHE
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode
from rotation_probe import transformed

OUT=HERE/"proof46"

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(TRIAL/"result.json")
    data=read(CACHE/"result.json")
    for d,info in [(TRIAL,base),(CACHE,data)]:
        reg=read(d/"registration.json")
        assert digest(d/"registration.json")==info["registration"] and reg["actor"]==digest(actor)
        assert reg["train"]==digest(FOLDER/"train.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),cache=digest(CACHE/"result.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="Reconstruct each complete positive training tape from single46, validate physical success and exactly one difference from greedy using original policy inputs. Store hidden layer input and command per step, segmented by lengths. No tuning. A candidate matching every action on such a tape is a sufficient but not necessary condition for solving this training task."))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    net=policy(actor,"cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    hashes={}
    counts=Counter()
    for file,h in data["files"].items():
        if (HERE/"verified-target.json").exists():return
        f=TRIAL/Path(file).with_suffix(".json")
        assert digest(f)==base["files"][f.name] and digest(CACHE/file)==h
        records=read(f)
        path=OUT/file
        if not path.exists():
            features=[]
            actions=[]
            changed=[]
            lengths=[]
            parent=[]
            with np.load(CACHE/file,allow_pickle=False) as t:
                ii,aa=np.where(t["r"]>0)
                ids,g,steps=t["index"],t["g"],t["step"]
                for j,a,tape in zip(ii,aa,records,strict=True):
                    if not tape["success"]:continue
                    idx,o,pos=int(ids[j]),int(g[j]),int(steps[j])
                    row=rows[idx]
                    row=transformed(row,o%4,o>=4) if o else row
                    assert tape["name"]==row["name"] and a==int(tape["commands"][pos])
                    env=course.CourseRide(row)
                    for k,c in enumerate(tape["commands"]):
                        features.append(encode(env.view()))
                        actions.append(int(c))
                        changed.append(k==pos)
                        assert env.step(int(c))[1]==(k+1==tape["steps"])
                    assert env.record()==tape
                    lengths.append(tape["steps"])
                    parent.append(idx*8+o)
            if not actions:continue
            captured.clear()
            q=torch.cat([net(*batch(features[j:j+32],"cpu")) for j in range(0,len(features),32)])
            feat=torch.cat(captured)
            captured.clear()
            assert np.array_equal(q.argmax(1).numpy()!=actions,changed)
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,head=feat.numpy(),actions=actions,changed=changed,lengths=lengths,parent=parent)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            assert len(z["parent"])==sum(int(c["success"]) for c in records)
            assert z["changed"].sum()==len(z["parent"]) and sum(z["lengths"])==len(z["actions"])
            counts.update(episodes=len(z["parent"]),distinct=len(set(z["parent"])),commands=len(z["actions"]))
        if int(f.stem)%160==0:print(file,dict(counts),flush=True)
    hook.remove()
    assert counts["episodes"]==base["counts"]["success"]==1050
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
