"""Воспроизвести на train одну первую замену на команду другого успешного агента."""
from pathlib import Path
from collections import defaultdict, Counter
import gzip
import json
import torch
import numpy as np
from service_peers48 import OUT as TRIAL,SOURCE,DONORS,replay
from service_post48 import rows_of,capture
from service_near48 import collect
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
OUT=HERE/"peer-action48"

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    source=read(TRIAL/"result.json")
    assert source["registration"]==digest(TRIAL/"registration.json")
    assert read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    orig,rows,tapes,first=rows_of(0)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),collector=digest(HERE/"service_near48.py"),helper=digest(HERE/"service_post48.py"),
        design="For verified winners from two separate phase 103 peers on failed 144 train episodes, try just their first changed command and restore 144. Distinct actions, one physical episode per intervention, even on overlapping maps. Reuse first actions from phase 150. CPU only. Verify each tape."))
    net=policy(SOURCE/"weights.pt","cpu")
    cases=defaultdict(list)
    for name in DONORS:
        for record in source["extra"][name]:
            i,s,a=[record[k]for k in ("i","step","action")]
            assert not tapes[i]["success"]
            key=f"{name}/{i//20*20:04d}.json.gz"
            path=TRIAL/key
            assert digest(path)==source["files"][key]
            t=json.loads(gzip.decompress(path.read_bytes()))[i%20]
            assert t["success"] and t["commands"].startswith(tapes[i]["commands"][:s]+str(a)) and str(a)!=tapes[i]["commands"][s]
            cases[i,s,a].append(name)
    extras=sorted(set(k[0]for k in cases))
    assert len(extras)==source["union"]
    collected=[]
    counts=Counter(parents=len(extras),unique=len(cases))
    covered=set()
    for i in extras:
        if (HERE/"verified-target.json").exists():return
        t=tapes[i];row=rows[i]
        actions=sorted((s,a)for k,s,a in cases if k==i)
        n=max(s for s,a in actions)+1
        mask=np.zeros((n,8),dtype=bool)
        for s,a in actions:mask[s,a]=s>0
        # The collector needs the full sequence through its first public repeat.
        seen=set()
        sim=course.CourseRide(row)
        for c in t["commands"]:
            v=sim.view()
            if v in seen:break
            seen.add(v)
            sim.step(int(c))
        assert len(seen)>=n
        masks=np.zeros((len(seen),8),dtype=bool)
        masks[:n]=mask
        results={(s,a):first[i]["rides"][a]for s,a in actions if not s}
        if masks.any():
            results.update({(s,a):v for s,a,v in collect(net,row,t,np.arange(len(seen)),masks)})
        assert sorted(results)==actions
        for s,a in actions:
            rec=results[s,a]
            replay(row,rec)
            counts.update(wins=rec["success"],first=s==0,first_won=s==0 and rec["success"],
                new_commands=(rec["steps"]-s if s else 0),new_attempts=s>0,full_commands=rec["steps"])
            if rec["success"]:covered.add(i)
            for name in cases[i,s,a]:counts.update({name+"_won":rec["success"],name+"_all":1})
            collected.append(dict(i=i,step=s,action=a,peers=cases[i,s,a],record=rec))
    counts.update(success_parents=len(covered))
    f=OUT/"cases.json.gz"
    b=gzip.compress(json.dumps(collected,separators=(",",":")).encode(),compresslevel=3,mtime=0)
    if not f.exists():
        tmp=f.with_suffix(".tmp")
        tmp.write_bytes(b)
        tmp.replace(f)
    assert json.loads(gzip.decompress(f.read_bytes()))==collected
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),cases=digest(f),counts=counts))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
