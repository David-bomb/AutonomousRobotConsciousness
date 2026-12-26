"""Переносимость выигранных учебных маршрутов от двух доноров фазы 103 к сети фазы 144."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from service_residual48 import SOURCE,PARENT,DONORS,COVERAGE
from service_post48 import rows_of
from service_start48 import OUT as TRIAL
from service_leaf_training import policy
from retry_candidates import rides
from frontier_data import FOLDER
from protocol import HERE,course,read,digest,SEED

OUT=HERE/"peers48"
def replay(row,record):
    sim=course.CourseRide(row)
    for j,c in enumerate(record["commands"]):
        assert sim.step(int(c))[1]==(j+1==record["steps"])
    assert sim.record()==record

def greedy(root,j,net,rows):
    path=root/f"{j:04d}.json.gz"
    if not path.exists():
        t=rides(net,rows,0.,SEED)
        tmp=path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(json.dumps(t,separators=(",",":")).encode(),compresslevel=3,mtime=0))
        tmp.replace(path)
    t=json.loads(gzip.decompress(path.read_bytes()))
    assert len(t)==len(rows)
    for row,rec in zip(rows,t,strict=True):
        assert rec["name"]==row["name"] and rec["steps"]==len(rec["commands"])
        replay(row,rec)
    return t,path

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    if (HERE/"verified-target.json").exists():return
    orig,rows,tapes,first=rows_of(0)
    assert rows==orig and sum(t["success"]for t in tapes)==373
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),family=digest(HERE/"family45/registration.json"),coverage=digest(COVERAGE),
        collector=digest(HERE/"retry_candidates.py"),reader=digest(HERE/"service_post48.py"),
        donors={k:digest(f/"weights.pt") for k,f in DONORS.items()},
        design="Frozen phase 103 models from the predeclared selection in phase 155. Greedy start-to-end native train only, one rollout per parent and model. Replay every ride. First difference from 144 on transfers; use native successes only. No new dev or other evaluation, CPU inference."))
    hashes={}
    selected={}
    totals={}
    for name,p in DONORS.items():
        root=OUT/name
        root.mkdir(exist_ok=True)
        counts=Counter()
        options=[]
        net=policy(p/"weights.pt","cpu")
        assert read(p/"summary.json")["config"]["source_weights"]==digest(PARENT/"weights.pt")
        for j in range(0,960,20):
            if (HERE/"verified-target.json").exists():return
            data,f=greedy(root,j,net,rows[j:j+20])
            hashes[f.relative_to(OUT).as_posix()]=digest(f)
            for i,t in enumerate(data,j):
                ref=tapes[i]
                counts.update(maps=1,won=t["success"],commands=t["steps"],same=t["commands"]==ref["commands"],
                    both=ref["success"] and t["success"],lost=ref["success"] and not t["success"])
                if not t["success"] or ref["success"]:continue
                k=next(k for k,(a,b)in enumerate(zip(t["commands"],ref["commands"])) if a!=b)
                a=int(t["commands"][k])
                counts.update(extra=1,first=(k==0),later=(k>0))
                options.append(dict(i=i,step=k,action=a,actual_return=t["actual_return"],length=t["steps"]))
            if j%200==0:print(name,j,dict(counts),flush=True)
        assert counts["maps"]==960 and counts["extra"]+counts["both"]==counts["won"] and counts["both"]+counts["lost"]==373
        selected[name]=options
        totals[name]=counts
        print(name,dict(counts),flush=True)
    by_name=[{v["i"]for v in z}for z in selected.values()]
    union=len(set.union(*by_name))
    overlap=len(set.intersection(*by_name))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=hashes,counts=totals,extra=selected,
        union=union,overlap=overlap))
    print("extra",union,"both",overlap,flush=True)

if __name__=="__main__":main()
