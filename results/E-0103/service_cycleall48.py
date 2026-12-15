"""Альтернативы всех семи других действий в каждом периодическом участке train."""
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
OUT=HERE/"cycleall48"

def select():
    x,(a,b,reward),_=data_of(0)
    z={k:v.numpy()for k,v in x.items()}
    old=mask(z)
    col=np.arange(8)[None]
    period=np.zeros_like(z["step"],dtype=bool)
    report=read(TRIAL/"result.json")
    assert report["registration"]==digest(TRIAL/"registration.json")and report["records"]==digest(TRIAL/"parents.json")
    items=read(TRIAL/"parents.json")
    for row in items:
        if row["period"]:
            section=(z["index"]==row["index"])&(z["step"]>=row["onset"])
            assert section.sum()==row["period"]
            period|=section
    wanted=period[:,None]&(col!=a.numpy()[:,None])
    assert wanted.sum()==15372 and (wanted&~old).sum()==12720
    assert (period&(z["won"]!=0)).sum()==0
    return z,items,wanted,old,reward.numpy()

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
        source=digest(BANK/"0/result.json"),trial=digest(TRIAL/"result.json"),collector=digest(HERE/"service_near48.py"),
        checker=digest(HERE/"teacher_fork_probe.py"),detail=digest(HERE/"service_cycle48.py"),
        design="All 2196 distinct observations inside 196 confirmed periodic suffixes from the native training bank. Complete coverage of all seven alternatives, reusing 2652 already measured and collecting 12720 new ones until physical termination. One substitution, greedy continuation from same frozen actor. Replay each additional win. Report which parents gain a solution including those only rescued outside a cycle so far. No parameter updates."))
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
        ct=Counter(maps=1,positions=item["period"],onset=int(item["onset"]==0),known=int((wanted&old)[idx].sum()))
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
        before=item["values"]["within"]
        earlier=item["values"]["earlier"]
        success=wanted[idx]&(value[idx]>0.)
        solved=int(success.any())
        assert before<=solved and before==int((r[idx][wanted[idx]]>0.).any())
        ct.update(initial=before,solved=solved,only_earlier=earlier*(1-solved),only_within=solved*(1-earlier),
            both=earlier*solved,either=max(earlier,solved),new_in_cycle=solved-before,new_overall=(solved-before)*(1-earlier),
            wins=int(success.sum()),sites=int(success.any(1).sum()),first_in_cycle=int(success[item["onset"]].any()))
        parents.append(dict(index=i,task=row["task_id"],period=item["period"],counts=ct))
        band="p1"if item["period"]==1 else("p2"if item["period"]==2 else("p3to8"if item["period"]<=8 else "plong"))
        for k in ("all",band,t["status"]):counts[k].update(ct)
        if n%10==0:print(n,dict(counts["all"]),flush=True)
    ct=counts["all"]
    assert ct["maps"]==196 and ct["additional"]==12720 and ct["known"]==2652 and ct["initial"]==27
    assert ct["either"]==73+ct["new_overall"] and ct["positions"]==2196
    f=OUT/"returns.npy"
    if not f.exists():
        temp=OUT/"returns-tmp.npy"
        np.save(temp,value)
        temp.replace(f)
    course.register(OUT/"parents.json",parents)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),data=digest(f),counts=counts,files=hashes,
        records=digest(OUT/"parents.json"),limits="All alternatives during first cycle only. Earlier moves use the original partial coverage."))
    assert np.array_equal(verified().numpy(),value)
    print(dict(ct),flush=True)
if __name__=="__main__":main()
