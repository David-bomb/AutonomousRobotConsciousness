"""Подготовить ориентации реальных выездов со станции. Проверка целиком по командам."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_depart45 import OUT as TRIAL
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode,MOVES
from service_leaf_training import policy
from rotation_probe import transformed,action_map

OUT=HERE/"reverse46"
SOURCE=HERE/"runs/grpo-g4-turnstart45-rotate-512-s95002-elite-transfer/1024"
MAPS=np.array([action_map(g%4,g>=4) for g in range(8)])

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(SOURCE/"summary.json")["dev"]==46
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="All 1156 physically reached distinct train service departure states from phase 105 and eight D4 orientations. All positive outcomes replayed in full, with identical per-command transformed prefixes and original station type. Cache input to unchanged 128 neurons of actor 46. No assumed new-actor outcomes or directional advice."))
    records=[]
    for file,h in read(TRIAL/"result.json")["files"].items():
        f=TRIAL/file
        assert digest(f)==h
        records.extend(read(f))
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    assert len(rows)==960 and len(records)==1156 and all("train" in row["name"] for row in rows.values())
    net=policy(actor,"cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    hashes={}
    counts=Counter()
    for i in range(0,len(records),16):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.npz"
        part=records[i:i+16]
        if not path.exists():
            features=[]
            rewards=[]
            reverse=[]
            cmd=0
            attempts=0
            for z in part:
                row=rows[z["task"]]
                p=z["step"]
                prefix=z["rides"][z["greedy"]]["commands"][:p]
                for g in range(8):
                    rot=transformed(row,g%4,g>=4)
                    sim=course.CourseRide(rot)
                    for c in prefix:assert not sim.step(int(MAPS[g,int(c)]))[1]
                    v=sim.view()
                    assert v.window[1][1]==z["site"] and v.moved
                    dx,dy=v.last_move.value
                    b=int(MAPS[g,z["back"]])
                    assert MOVES[b].value==(-dx,-dy)
                    reverse.append(b)
                    features.append(encode(v))
                    r=np.zeros(8,np.float32)
                    for a,t in enumerate(z["rides"]):
                        if not t["success"]:continue
                        assert t["commands"].startswith(prefix+str(a))
                        env=course.CourseRide(rot)
                        for j,c in enumerate(t["commands"]):
                            if j==p:assert env.view()==v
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
            assert torch.all(feat[:,585:587].sum(1)==1)
            captured.clear()
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,head=feat.numpy(),q=q.numpy(),r=np.stack(rewards),back=np.array(reverse),cmd=cmd,attempts=attempts)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            r=z["r"].reshape(-1,8,8)
            assert r.shape==(len(part),8,8)
            assert all(np.array_equal(r[:,0],r[:,g,MAPS[g]]) for g in range(8))
            only=(r[:,0]>0).sum(1)==1
            right=r[np.arange(len(part)),0,z["back"][::8]]>0
            counts.update(rows=len(z["q"]),commands=int(z["cmd"]),verified=int(z["attempts"]),
                          states=len(part),positive=int((r[:,0].max(1)>0).sum()),reverse_only=int((only&right).sum()))
        if i%192==0:print(i,counts,flush=True)
    hook.remove()
    assert counts["verified"]==4845*8 and counts["positive"]==705 and counts["reverse_only"]==20
    course.register(OUT/"result.json",dict(files=hashes,registration=digest(OUT/"registration.json"),counts=counts))
    print(counts,flush=True)

if __name__=="__main__":main()
