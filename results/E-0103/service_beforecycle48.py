"""Сопоставить все альтернативы до первого цикла и внутри него на тех же 196 картах."""
from pathlib import Path
from collections import Counter,defaultdict
import torch
import numpy as np
import gzip
import json
from protocol import HERE,digest,course,read
from service_post48 import rows_of,mask,project
from service_postcredit48_v2 import data_of,BANK,SOURCE
from service_cycle48 import OUT as TRIAL
from service_near48 import collect
from service_leaf_training import policy
from frontier_data import FOLDER
from service_cycleall48 import OUT as INNER,verified as completed,select as inside

OUT=HERE/"beforecycle48"

def select():
    z,items,cycle,old,r=inside()
    filled=completed().numpy()
    assert np.array_equal(filled[~cycle],r[~cycle]) and np.array_equal(filled[old],r[old])
    prior=np.zeros_like(z["step"],dtype=bool)
    for row in items:
        if row["period"]:
            section=(z["index"]==row["index"])&(z["step"]<row["onset"])
            assert section.sum()==row["onset"]
            prior|=section
    wanted=prior[:,None]&(np.arange(8)[None]!=z["action"][:,None])
    assert not (cycle&wanted).any()and wanted.sum()==45311 and (wanted&~old).sum()==36893
    assert (prior&(z["won"]!=0)).sum()==0
    return z,items,wanted,old,filled

def verified():
    receipt=read(OUT/"result.json")
    assert receipt["registration"]==digest(OUT/"registration.json")and receipt["data"]==digest(OUT/"returns.npy")
    assert read(OUT/"registration.json")["source"]==digest(BANK/"0/result.json")
    assert read(OUT/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    assert all(digest(OUT/k)==v for k,v in receipt["files"].items())
    return torch.from_numpy(np.load(OUT/"returns.npy",allow_pickle=False))

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    z,items,wanted,old,r=select()
    native,rows,tapes,first=rows_of(0)
    assert native==rows and len(rows)==len(items)==960
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        source=digest(BANK/"0/result.json"),trial=digest(TRIAL/"result.json"),inside=digest(INNER/"result.json"),collector=digest(HERE/"service_near48.py"),
        checker=digest(HERE/"teacher_fork_probe.py"),detail=digest(HERE/"service_cycle48.py"),
        design="Exhaust the remaining 36893 unmeasured alternatives in all 6473 states before cycle onset in 196 native failed training trajectories. Reuse 8418 previously measured moves and all 15372 options from the first observed cycle. Same simulator and continuation as for the check inside the first period. All alternatives until first repeated observation, no intervention at assessment.") )
    net=policy(actor,"cpu")
    value=r.copy()
    extra=wanted&~old
    hashes={}
    parents=[]
    counts=defaultdict(Counter)
    gap=z["q"].max(1,keepdims=True)-z["q"]
    assert gap.shape==extra.shape
    cases=[item for item in items if item["period"]]
    for n,item in enumerate(cases):
        if (HERE/"verified-target.json").exists():return
        i=item["index"]
        row,t=rows[i],tapes[i]
        assert item["task_id"]==row["task_id"]
        idx=np.flatnonzero(z["index"]==i)
        path=OUT/f"{i:04d}.json.gz"
        if not path.exists():
            rec=collect(net,row,t,z["step"][idx],extra[idx])
            temp=path.with_suffix(".tmp")
            temp.write_bytes(gzip.compress(json.dumps(dict(task=row["task_id"],records=rec),separators=(",",":")).encode(),compresslevel=3,mtime=0))
            temp.replace(path)
        hashes[path.name]=digest(path)
        obj=json.loads(gzip.decompress(path.read_bytes()))
        assert obj["task"]==row["task_id"]and [s[:2]for s in obj["records"]]==np.argwhere(extra[idx]).tolist()
        ct=Counter(maps=1,positions=item["onset"],known=int((wanted&old)[idx].sum()))
        for j,c,p in obj["records"]:
            assert p["name"]==t["name"]and p["steps"]==len(p["commands"])
            assert p["commands"].startswith(t["commands"][:j]+str(c))
            assert p["success"]==(p["status"]=="SUCCESS")
            assert gap[idx[j],c]>.50
            if p["success"]:
                assert .85<=p["actual_return"]<=1 and project(row,p,0)==p
            else:assert p["actual_return"]==0.
            value[idx[j],c]=p["actual_return"]
            ct.update(additional=1,commands=p["steps"],new_commands=p["steps"]-j,additional_wins=int(p["success"]))
        before=item["values"]["earlier"]
        within=int((r[idx[item["onset"]:]]>0.).any())
        success=wanted[idx]&(value[idx]>0.)
        solved=int(success.any())
        assert before<=solved and before==int((r[idx][wanted[idx]]>0.).any())
        ct.update(initial=before,solved=solved,only_earlier=solved*(1-within),only_within=within*(1-solved),
            both=within*solved,either=max(within,solved),new_early=solved-before,new_overall=(solved-before)*(1-within),
            wins=int(success.sum()),sites=int(success.any(1).sum()),first=int(success[0].any()))
        if solved:
            positions=np.flatnonzero(success.any(1))
            ct.update(first_success=int(positions[0]),last_success=int(positions[-1]),lead=int(item["onset"]-positions[-1]))
        parents.append(dict(index=i,task=row["task_id"],period=item["period"],counts=ct))
        band="p1"if item["period"]==1 else("p2"if item["period"]==2 else("p3to8"if item["period"]<=8 else "plong"))
        for k in ("all",band,t["status"]):counts[k].update(ct)
        if n%10==0:print(n,dict(counts["all"]),flush=True)
    ct=counts["all"]
    assert ct["maps"]==196 and ct["additional"]==36893 and ct["known"]==8418 and ct["initial"]==69
    assert ct["either"]==73+ct["new_overall"] and ct["positions"]==6473
    assert ct["only_within"]+ct["both"]==28
    f=OUT/"returns.npy"
    if not f.exists():
        temp=OUT/"returns-tmp.npy"
        np.save(temp,value)
        temp.replace(f)
    course.register(OUT/"parents.json",parents)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),data=digest(f),counts=counts,files=hashes,
        records=digest(OUT/"parents.json"),limits="All seven alternatives until the first complete view repeats on 196 training maps. Only a single substitution followed by the frozen original actor. No search after first repeated observation."))
    assert np.array_equal(verified().numpy(),value)
    print(dict(ct),flush=True)
if __name__=="__main__":main()
