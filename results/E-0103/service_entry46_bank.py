"""Повернуть только собственные решения в момент доступности услуги, заново воспроизвести выигрыши."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_entry46 import OUT as TRIAL,SOURCE
from service_window_profile import observe
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode,MOVES
from service_leaf_training import policy
from rotation_probe import transformed,action_map

OUT=HERE/"entry46-bank"
MAPS=np.array([action_map(g%4,g>=4) for g in range(8)])

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(TRIAL/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="First service choice verified in all orientations with observed success commands. Cache head input of 46. Keep failure rows for teacher preservation. No conditional action rules or special handling at inference."))
    records={}
    src=read(TRIAL/"result.json")
    for file,h in src["files"].items():
        f=TRIAL/file
        assert digest(f)==h
        records.update(read(f))
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    assert len(rows)==960 and len(records)==738 and all("train" in row["name"] for row in rows.values())
    net=policy(actor,"cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    hashes={}
    counts=Counter()
    for i in range(0,len(records),16):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.npz"
        part=list(records)[i:i+16]
        if not path.exists():
            features=[]
            rewards=[]
            services=[]
            cmd=0
            attempts=0
            for tid in part:
                z=records[tid]
                row=rows[tid]
                pos=z["step"]
                prefix=z["rides"][z["greedy"]]["commands"][:pos]
                for g in range(8):
                    rot=transformed(row,g%4,g>=4)
                    sim=course.CourseRide(rot)
                    for c in prefix:assert not sim.step(int(MAPS[g,int(c)]))[1]
                    v=sim.view()
                    assert v.window[1][1] not in "FR"
                    features.append(encode(v))
                    service=np.array([observe(v,j)["accept"] for j in range(8)])
                    assert service.any() and service[MAPS[g]].tolist()==[k=="service" for k in z["actions"]]
                    services.append(service)
                    r=np.zeros(8,np.float32)
                    for a,t in enumerate(z["rides"]):
                        if not t["success"]:continue
                        assert t["commands"].startswith(prefix+str(a))
                        env=course.CourseRide(rot)
                        for j,c in enumerate(t["commands"]):
                            if j==pos:assert env.view()==v
                            assert env.step(int(MAPS[g,int(c)]))[1]==(j+1==t["steps"])
                        tr=env.record()
                        assert all(tr[k]==t[k] for k in ("success","status","steps","bumps","shortest","actual_return","refuels","repairs"))
                        r[MAPS[g,a]]=tr["actual_return"]
                        cmd+=tr["steps"]
                        attempts+=1
                    rewards.append(r)
            captured.clear()
            q=torch.cat([net(*batch(features[j:j+32],"cpu")) for j in range(0,len(features),32)])
            feat=torch.cat(captured)
            assert q.argmax(1)[::8].tolist()==[records[tid]["greedy"] for tid in part]
            captured.clear()
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,head=feat.numpy(),q=q.numpy(),r=np.stack(rewards),service=np.stack(services),cmd=cmd,attempts=attempts)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            r=z["r"].reshape(-1,8,8)
            assert r.shape==(len(part),8,8)
            assert all(np.array_equal(r[:,0],r[:,g,MAPS[g]]) for g in range(8))
            service=z["service"][::8]
            only=((r[:,0]>0)&service).any(1)&~((r[:,0]>0)&~service).any(1)
            counts.update(rows=len(z["q"]),commands=int(z["cmd"]),verified=int(z["attempts"]),
                          states=len(part),positive=int((r[:,0].max(1)>0).sum()),service_only=int(only.sum()))
        if i%160==0:print(i,counts,flush=True)
    hook.remove()
    assert counts["verified"]==src["total"]["wins"]*8 and counts["positive"]==src["total"]["accessible"]
    course.register(OUT/"result.json",dict(files=hashes,registration=digest(OUT/"registration.json"),counts=counts))
    print(counts,flush=True)

if __name__=="__main__":main()
