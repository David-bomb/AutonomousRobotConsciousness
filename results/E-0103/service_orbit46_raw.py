"""Восстановить входы CNN из полных физических префиксов, не из признаков обученной головы."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_orbit46 import OUT as RUNS,SOURCE
from service_orbit46_views import OUT as CACHE
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode
from rotation_probe import transformed

OUT=HERE/"orbit46-raw"

def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"result.json")
    data=read(CACHE/"result.json")
    for d,info in [(RUNS,base),(CACHE,data)]:
        assert digest(d/"registration.json")==info["registration"] and read(d/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"result.json"),cache=digest(CACHE/"result.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="Reconstruct corresponding BlindView input before CNN for each row in orbit46-views by replaying the original train commands up to the exact step. No additional policy features or labels. Check every position, orientation and original command, verify actual termination of recorded successes."))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    hashes={}
    counts=Counter()
    for file,h in data["files"].items():
        if (HERE/"verified-target.json").exists():return
        f=RUNS/Path(file).with_suffix(".json")
        assert digest(f)==base["files"][f.name] and digest(CACHE/file)==h
        path=OUT/file
        if not path.exists():
            records=read(f)
            with np.load(CACHE/file,allow_pickle=False) as cache:
                ids,g,steps,a,w=map(cache.__getitem__,("index","g","step","action","won"))
                features=[]
                last=None
                for i,(idx,o,j,act,win) in enumerate(zip(ids,g,steps,a,w,strict=True)):
                    if last!=(idx,o):
                        row=rows[idx]
                        tape=records[row["task_id"]]["records"][o]
                        task=transformed(row,int(o)%4,bool(o>=4)) if o else row
                        assert task["name"]==tape["name"]
                        env=course.CourseRide(task)
                        t=0
                        last=idx,o
                    while t<j:
                        assert not env.step(int(tape["commands"][t]))[1]
                        t+=1
                    assert t==j and act==int(tape["commands"][t]) and win==bool(tape["success"])
                    features.append(encode(env.view()))
                    t+=1
                    assert env.step(int(act))[1]==(t==tape["steps"])
                    if win and t==tape["steps"]:assert env.record()==tape
                grids,geo,local=(x.numpy() for x in batch(features,"cpu"))
                assert np.array_equal(local,cache["head"][:,544:])
                packed=grids[:,:,::2]|(grids[:,:,1::2]<<4)
                tmp=path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,packed=packed,geometry=geo,local=local,q=cache["q"],r=cache["r"],won=w,action=a)
                tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            counts.update(rows=len(z["action"]),won=int(z["won"].sum()),other=int((~z["won"]).sum()))
        if int(path.stem)%160==0:print(file,counts,flush=True)
    assert counts["rows"]==151922 and counts["won"]==150261 and counts["other"]==1661
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
