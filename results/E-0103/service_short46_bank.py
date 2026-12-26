"""Воспроизвести 372 учебных финиша во всех восьми ориентациях для обучения выходного слоя."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_short46_v2 import OUT as TRIAL,SOURCE
from frontier_data import FOLDER,shape
from protocol import HERE,course,read,digest
from policy_impl import batch,encode
from service_leaf_training import policy
from rotation_probe import transformed,action_map
from diagonal_projection import extract

OUT=HERE/"short46-bank"

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(TRIAL/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),orientation=digest(HERE/"rotation_probe.py"),extract=digest(HERE/"diagonal_projection.py"),
        design="Replay all 372 successful short46-v2 tapes on all eight orientations from native starts and verify results. Frozen features immediately before final linear layer. Only train trajectories."))
    records={}
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"]
    for file,h in src["files"].items():
        f=TRIAL/file
        assert digest(f)==h
        records.update({k:v["shorter"] for k,v in read(f).items() if v["shorter"]["success"]})
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    assert len(rows)==960 and len(records)==372 and all("train" in row["name"] for row in rows.values())
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    net=policy(actor,"cpu")
    hashes={}
    counts=Counter()
    for i in range(0,len(records),8):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.npz"
        part=list(records)[i:i+8]
        if not path.exists():
            features=[]
            actions=[]
            lengths=[]
            rewards=[]
            for tid in part:
                t=records[tid]
                row=rows[tid]
                assert row["name"]==t["name"] and t["success"]
                for g in range(8):
                    rot=transformed(row,g%4,g>=4)
                    assert shape(rot["grid"]) not in excluded
                    sim=course.CourseRide(rot)
                    m=action_map(g%4,g>=4)
                    for j,c in enumerate(t["commands"]):
                        features.append(encode(sim.view()))
                        a=int(m[int(c)])
                        actions.append(a)
                        rewards.append(t["actual_return"])
                        assert sim.step(a)[1]==(j+1==t["steps"])
                    tr=sim.record()
                    assert all(tr[k]==t[k] for k in ("success","status","steps","bumps","shortest","actual_return","refuels","repairs"))
                    lengths.append(t["steps"])
            h,q=map(torch.cat,zip(*(extract(net,batch(features[j:j+32],"cpu")) for j in range(0,len(features),32))))
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,h=h.numpy(),q=q.numpy(),action=actions,reward=np.array(rewards,np.float32),lengths=lengths)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            a=z["action"]
            p=z["q"].argmax(1)
            assert z["h"].shape==(sum(z["lengths"]),128) and len(z["lengths"])==len(part)*8
            assert np.all(z["lengths"].reshape(-1,8)==z["lengths"][::8,None])
            counts.update(maps=len(part),commands=len(a),diagonals=int((a>=4).sum()),predicted=int((p>=4).sum()),
                          correct=int(((a==p)&(a>=4)).sum()),correct_axis=int(((a==p)&(a<4)).sum()))
        if i%80==0:print(i,counts,flush=True)
    assert counts["commands"]==sum(t["steps"] for t in records.values())*8
    course.register(OUT/"result.json",dict(files=hashes,registration=digest(OUT/"registration.json"),counts=counts))
    print(counts,flush=True)

if __name__=="__main__":main()
