"""Внести новые подтверждённые первые действия в учебные примеры фазы 104."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from service_turn_start_train import TRIAL as BASE,load
from service_turn_start_bank import MAPS
from service_orbit46 import OUT as RUNS,SOURCE,KEYS
from service_all46 import OUT as TRIAL
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from rotation_probe import transformed

OUT=HERE/"refresh46"

def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=load()
    initial=base["rewards"].numpy().reshape(960,8,8)
    for folder in (RUNS,TRIAL):
        cfg=read(folder/"registration.json")
        assert read(folder/"result.json")["registration"]==digest(folder/"registration.json")
        assert cfg["actor"]==digest(actor) and cfg["train"]==digest(FOLDER/"train.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(BASE/"result.json"),first=digest(TRIAL/"result.json"),rollout=digest(RUNS/"result.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="Update only first action reward targets from phase 104. Cumulative levels: original, all orbit successes projected to native, additional native first-action-only wins, all native one-change wins. Use maximum witnessed return per action; verify every new returned value by physical replay of the same tape in each of four train rotations. No assumption that the first command guarantees a win with another continuation."))
    original={}
    for file,h in read(RUNS/"result.json")["files"].items():
        assert digest(RUNS/file)==h
        original.update(read(RUNS/file))
    sweep=read(TRIAL/"result.json")
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    stats=Counter()
    files={}
    for start in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.npz"
        if not path.exists():
            values=[]
            verified=commands=0
            for i in range(start,start+20):
                row=rows[i]
                records=original[row["task_id"]]
                pools=[[v["record"] for v in records["success"].values()],[],[]]
                if not records["records"][0]["success"]:
                    file=TRIAL/f"{i:04d}.json.gz"
                    assert digest(file)==sweep["files"][file.name]
                    src=json.loads(gzip.decompress(file.read_bytes()))
                    assert src["task"]==row["task_id"]
                    for pos,group in zip(src["steps"],src["records"],strict=True):
                        pools[1 if pos==0 else 2].extend(v for v in group if v["success"])
                val=initial[i,:4].copy()
                levels=[val.copy()]
                checks=[]
                for tapes in pools:
                    by_action={}
                    for t in tapes:
                        a=int(t["commands"][0])
                        if a not in by_action or t["actual_return"]>by_action[a]["actual_return"]:by_action[a]=t
                    for a,t in by_action.items():
                        if np.float32(t["actual_return"])<=val[0,a]:continue
                        checks.append(t)
                        val[np.arange(4),MAPS[:4,a]]=t["actual_return"]
                    levels.append(val.copy())
                for g in range(4):
                    if not checks:continue
                    rot=transformed(row,g,False) if g else row
                    for t in checks:
                        env=course.CourseRide(rot)
                        for j,c in enumerate(t["commands"]):
                            assert env.step(int(MAPS[g,int(c)]))[1]==(j+1==t["steps"])
                        tr=env.record()
                        assert all(tr[k]==t[k] for k in KEYS)
                        verified+=1
                        commands+=tr["steps"]
                values.append(levels)
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,r=np.array(values),verified=verified,commands=commands)
            tmp.replace(path)
        files[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as t:
            y=t["r"]
            assert y.shape==(20,4,4,8) and np.all(y[:,1:]>=y[:,:-1])
            assert all(np.array_equal(y[:,:,0],y[:,:,k,:][:,:,MAPS[k]]) for k in range(4))
            assert np.array_equal(y[:,0],initial[start:start+20,:4])
            stats.update(verified=int(t["verified"]),commands=int(t["commands"]))
            for j in range(4):
                stats.update({f"parents{j}":int((y[:,j,0].max(1)>0).sum()),f"actions{j}":int((y[:,j,0]>0).sum())})
        if start%200==0:print(start,dict(stats),flush=True)
    assert stats["parents0"]==468 and stats["parents3"]>=615
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=stats,files=files))
    print(dict(stats),flush=True)

if __name__=="__main__":main()
