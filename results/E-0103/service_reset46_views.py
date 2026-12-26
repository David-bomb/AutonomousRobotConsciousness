"""Входы первого шага для пар новых стартов. Верификация поворотов каждой положительной ленты."""
from collections import Counter
import copy
from pathlib import Path
import numpy as np
import torch

from service_turn_start_train import SOURCE,UNITS
from service_turn_start_bank import MAPS
from service_orbit46 import KEYS
from service_reset46 import OUT as TRIAL,SOURCE as TEACHER,KINDS
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode
from rotation_probe import transformed

OUT=HERE/"reset46-views"

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(TRIAL/"registration.json")
    assert base["actor"]==digest(TEACHER/"weights.pt") and base["train"]==digest(FOLDER/"train.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),teacher=base["actor"],train=digest(FOLDER/"train.json"),
        registration=digest(TRIAL/"registration.json"),manifest=digest(TRIAL/"starts.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="Frozen 45 feature trunk, first moves obtained with frozen 46 on two types of new training start. Check physical outcome for every positive demonstration in each rotation. Include all zero-return cases. Final receipt after upstream hashes match for every sample."))
    samples=read(TRIAL/"starts.json")["samples"]
    net=policy(actor,"cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    hashes={}
    sources={}
    counts=Counter()
    for start in range(0,len(samples),16):
        if (HERE/"verified-target.json").exists():return
        file=TRIAL/f"{start:04d}.json"
        if not file.exists():break
        sources[file.name]=digest(file)
        path=OUT/f"{start:04d}.npz"
        part=samples[start:start+16]
        if not path.exists():
            features=[]
            rewards=[]
            cmd=attempts=0
            for info,rec in zip(part,read(file),strict=True):
                row=info["row"]
                assert rec["task"]==row["task_id"]
                for g in range(4):
                    rot=transformed(row,g,False) if g else row
                    sim=course.CourseRide(rot)
                    v=sim.view()
                    assert v.last_move is None and v.moved is None
                    features.append(encode(v))
                    reward=np.zeros(8,np.float32)
                    for a,t in enumerate(rec["rides"]):
                        if not t["success"]:continue
                        env=copy.deepcopy(sim)
                        for j,c in enumerate(t["commands"]):
                            assert env.step(int(MAPS[g,int(c)]))[1]==(j+1==t["steps"])
                        tr=env.record()
                        assert all(tr[k]==t[k] for k in KEYS)
                        reward[MAPS[g,a]]=tr["actual_return"]
                        cmd+=tr["steps"]
                        attempts+=1
                    rewards.append(reward)
            captured.clear()
            q=torch.cat([net(*batch(features[j:j+32],"cpu")) for j in range(0,len(features),32)])
            feat=torch.cat(captured)
            assert torch.all(feat[:,623]==1) and not net.head[:2](feat)[:,UNITS].any()
            captured.clear()
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,head=feat.numpy(),q=q.numpy(),r=np.stack(rewards),cmd=cmd,attempts=attempts,source=sources[file.name])
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as t:
            assert str(t["source"])==sources[file.name]
            r=t["r"].reshape(-1,4,8)
            assert len(r)==len(part) and all(np.array_equal(r[:,0],r[:,g,MAPS[g]]) for g in range(4))
            counts.update(rows=len(t["q"]),commands=int(t["cmd"]),verified=int(t["attempts"]),starts=len(r),positive=int((r[:,0].max(1)>0).sum()))
        if start%320==0:print(start,dict(counts),flush=True)
    hook.remove()
    if counts["starts"]!=len(samples) or not (TRIAL/"result.json").exists():
        print("partial",dict(counts),flush=True)
        return
    info=read(TRIAL/"result.json")
    assert info["files"]==sources and info["manifest"]==digest(TRIAL/"starts.json") and info["registration"]==digest(TRIAL/"registration.json")
    assert counts["verified"]==4*sum(info["counts"][key]["wins"] for key in KINDS)
    course.register(OUT/"result.json",dict(files=hashes,registration=digest(OUT/"registration.json"),complete=digest(TRIAL/"result.json"),counts=counts))
    print("complete",dict(counts),flush=True)

if __name__=="__main__":main()
