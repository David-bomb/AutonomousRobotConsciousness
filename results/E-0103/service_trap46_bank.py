"""Повернуть решения на парных развилках до тупика и после возврата, заново воспроизвести выигрыши."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_trap46 import OUT as TRIAL,SOURCE
from service_stuck_profile import degrees
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode,MOVES
from service_leaf_training import policy
from rotation_probe import transformed,action_map

OUT=HERE/"trap46-bank"
MAPS=np.array([action_map(g%4,g>=4) for g in range(8)])

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(TRIAL/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="Both sides of the first observed dead end with paired parents verified in all orientations with observed success commands. Cache head input of 46. Keep failure rows for teacher preservation. No conditional action rules or special handling at inference."))
    records={}
    src=read(TRIAL/"result.json")
    for file,h in src["files"].items():
        f=TRIAL/file
        assert digest(f)==h
        records.update(read(f))
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    assert len(rows)==960 and len(records)==616 and all("train" in row["name"] for row in rows.values())
    assert src["locations"]==digest(TRIAL/"positions.json")
    where=read(TRIAL/"positions.json")
    pairs=[tid for tid,z in where.items() if z["before"] is not None and z["after"] is not None]
    keys=[tid+"-"+str(where[tid][k]) for tid in pairs for k in ("before","after")]
    assert len(set(keys))==542 and all(k in records for k in keys)
    course.register(OUT/"pairs.json",pairs)
    net=policy(actor,"cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    hashes={}
    counts=Counter()
    for i in range(0,len(keys),16):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.npz"
        part=keys[i:i+16]
        if not path.exists():
            features=[]
            rewards=[]
            later=[]
            cmd=0
            attempts=0
            for key in part:
                z=records[key]
                tid=z["task"]
                row=rows[tid]
                pos=z["step"]
                prefix=z["rides"][z["greedy"]]["commands"][:pos]
                for g in range(8):
                    rot=transformed(row,g%4,g>=4)
                    sim=course.CourseRide(rot)
                    for c in prefix:assert not sim.step(int(MAPS[g,int(c)]))[1]
                    v=sim.view()
                    assert degrees(v)>=3
                    features.append(encode(v))
                    later.append(pos==where[tid]["after"])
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
            np.savez(tmp,head=feat.numpy(),q=q.numpy(),r=np.stack(rewards),later=np.stack(later),cmd=cmd,attempts=attempts)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            r=z["r"].reshape(-1,8,8)
            assert r.shape==(len(part),8,8)
            assert all(np.array_equal(r[:,0],r[:,g,MAPS[g]]) for g in range(8))
            late=z["later"][::8]
            assert np.array_equal(late,np.arange(len(part))%2==1)
            counts.update(rows=len(z["q"]),commands=int(z["cmd"]),verified=int(z["attempts"]),
                          states=len(part),positive=int((r[:,0].max(1)>0).sum()),later=int(late.sum()))
        if i%160==0:print(i,counts,flush=True)
    hook.remove()
    assert counts["verified"]==sum(t["success"] for k in keys for t in records[k]["rides"])*8 and counts["later"]==271
    course.register(OUT/"result.json",dict(files=hashes,registration=digest(OUT/"registration.json"),counts=counts,pairs=digest(OUT/"pairs.json")))
    print(counts,flush=True)

if __name__=="__main__":main()
