"""Физическая проверка поворотов выигрышных стартовых действий. Только 960 учебных карт."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_head_training import HEAD,UNITS
from service_family45 import SOURCE
from service_start44 import OUT as TRIAL
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode
from service_leaf_training import policy
from rotation_probe import transformed,action_map

OUT=HERE/"turn-start-bank"
MAPS=np.array([action_map(g%4,g>=4) for g in range(8)])

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(SOURCE/"summary.json")["dev"]==45
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),head=digest(HEAD/"result.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="All 960 train starts in eight orientations. For each of 2568 successful training tapes of phase 97, transform the actual commands and verify physical outcome in each orientation. Training goal is transfer of a proven first action, no assumption of winning if new actor controls remaining moves. Original 45 frozen feature trunk. For post-start interference reuse unique cached noninitial feature vectors from phase 98 after verifying frozen trunk and inactive rows."))
    original={}
    for file,h in read(TRIAL/"result.json")["files"].items():
        f=TRIAL/file
        assert digest(f)==h
        original.update(read(f))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    net=policy(actor,"cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    hashes={}
    counts=Counter()
    for i in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.npz"
        part=rows[i:i+20]
        if not path.exists():
            features=[]
            rewards=[]
            cmd=0
            attempts=0
            for row in part:
                group=original[row["task_id"]]
                for g in range(8):
                    rot=transformed(row,g%4,g>=4)
                    features.append(encode(course.CourseRide(rot).view()))
                    r=np.zeros(8,np.float32)
                    for a,t in enumerate(group["rides"]):
                        if not t["success"]:continue
                        env=course.CourseRide(rot)
                        for j,c in enumerate(t["commands"]):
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
            assert torch.all(feat[:,623]==1) and not net.head[:2](feat)[:,UNITS].any()
            captured.clear()
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,head=feat.numpy(),q=q.numpy(),r=np.stack(rewards),cmd=cmd,attempts=attempts)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            r=z["r"].reshape(-1,8,8)
            assert r.shape==(20,8,8)
            assert all(np.array_equal(r[:,0],r[:,g,MAPS[g]]) for g in range(8))
            counts.update(rows=len(z["q"]),commands=int(z["cmd"]),verified=int(z["attempts"]),
                          parents=len(r),positive=int((r[:,0].max(1)>0).sum()))
        if i%200==0:print(i,counts,flush=True)
    hook.remove()
    assert counts["verified"]==2568*8 and counts["positive"]==468
    course.register(OUT/"result.json",dict(files=hashes,registration=digest(OUT/"registration.json"),counts=counts))
    print(counts,flush=True)

if __name__=="__main__":main()
