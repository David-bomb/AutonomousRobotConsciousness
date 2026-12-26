"""Отличить изменение хода в одной точке от финиша полностью управляемой поездки на train."""
from collections import Counter
import torch
from pathlib import Path
from frontier_data import FOLDER
from service_entry46 import OUT as RUNS,SOURCE
from protocol import HERE,course,digest,read,SEED
from service_leaf_training import policy
from retry_candidates import rides

OUT=HERE/"retention46"
CANDIDATES={"strong":HERE/"preserve46/strong/512","verified":HERE/"orbit46fit/verified/512",
            "agreement":HERE/"orbit46fit/agreement/512"}

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    original=read(RUNS/"native/result.json")
    assert read(RUNS/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    refs={}
    for file,h in original["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):refs[t["name"]]=t
    assert len(refs)==960
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"native/result.json"),rollout=digest(HERE/"retry_candidates.py"),
        candidates={k:digest(f/"weights.pt") for k,f in CANDIDATES.items()},
        design="Frozen CPU diagnostic only. Full greedy train episode from native A for the 512-step preparations with strong anchor and strongest evidence. No action modifications or early truncation. Compare wins gained/lost vs native 46 on the same 960 parents. Never feed these measured evaluation outcomes into policy."))
    results={}
    for k,f in CANDIDATES.items():
        w=f/"weights.pt"
        assert digest(w)==read(f/"summary.json")["weights"]
        net=policy(w,"cpu")
        hashes={}
        total=Counter()
        for start in range(0,len(rows),20):
            if (HERE/"verified-target.json").exists():return
            path=OUT/k/f"{start:04d}.json"
            part=rows[start:start+20]
            if not path.exists():course.register(path,rides(net,part,0.,SEED))
            hashes[path.name]=digest(path)
            for row,t in zip(part,read(path),strict=True):
                assert row["name"]==t["name"]
                a=refs[row["name"]]
                flip=a["commands"]!=t["commands"]
                total.update(maps=1,won=t["success"],lost=int(a["success"] and not t["success"]),
                    gained=int(not a["success"] and t["success"]),changed_wins=int(flip and a["success"]),
                    changed_losses=int(flip and not a["success"]),steps=t["steps"],reward=t["actual_return"])
            if start%240==0:print(k,start,total["won"],flush=True)
        assert total["won"]==361+total["gained"]-total["lost"]
        course.register(OUT/k/"result.json",dict(registration=digest(OUT/"registration.json"),total=total,files=hashes))
        results[k]=total
        print(k,dict(total),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),results=results))

if __name__=="__main__":main()
