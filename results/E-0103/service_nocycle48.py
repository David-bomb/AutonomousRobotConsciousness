"""Полный перебор одной замены в 391 исходной неудаче без повтора наблюдения."""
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
from service_nativefork48 import verified as fork,select as junctions,OUT as FORK

OUT=HERE/"nocycle48"

def select():
    raw,(a,b,reward),i,alt=fork()
    row,fw,side,other,extra=junctions(raw)
    assert np.array_equal(i,row) and np.array_equal(alt,other)
    z={k:v.numpy()for k,v in raw.items()}
    old=mask(z)
    assert not (old&extra).any()
    wanted=np.zeros_like(old)
    items=read(TRIAL/"parents.json")
    assert read(TRIAL/"result.json")["records"]==digest(TRIAL/"parents.json")
    cases=[]
    for item in items:
        if item["period"]or item["status"]=="SUCCESS":continue
        assert item["status"]in ("BROKEN","EMPTY")and item["onset"]is None
        section=z["index"]==item["index"]
        assert section.sum()==item["values"]["steps"] and not z["won"][section].any()
        wanted[section]=np.arange(8)[None]!=z["action"][section,None]
        cases.append(item)
    assert len(cases)==391 and wanted.sum()==15233*7 and (wanted&old).sum()==19270
    assert (wanted&extra).sum()==1446 and (wanted&~old&~extra).sum()==85915
    return z,cases,wanted,old,extra,reward.numpy()

def verified():
    receipt=read(OUT/"result.json")
    assert receipt["registration"]==digest(OUT/"registration.json")and receipt["data"]==digest(OUT/"returns.npy")
    cfg=read(OUT/"registration.json")
    assert cfg["code"]==digest(Path(__file__))and cfg["actor"]==digest(SOURCE/"weights.pt")
    assert cfg["source"]==digest(BANK/"0/result.json")and cfg["fork"]==digest(FORK/"result.json")
    assert receipt["records"]==digest(OUT/"parents.json")and len(receipt["files"])==391
    assert all(digest(OUT/k)==v for k,v in receipt["files"].items())
    return torch.from_numpy(np.load(OUT/"returns.npy",allow_pickle=False))

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    z,cases,wanted,old,via_fork,r=select()
    native,rows,tapes,first=rows_of(0)
    assert native==rows and len(rows)==960
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        source=digest(BANK/"0/result.json"),trial=digest(TRIAL/"result.json"),fork=digest(FORK/"result.json"),collector=digest(HERE/"service_near48.py"),
        checker=digest(HERE/"teacher_fork_probe.py"),detail=digest(HERE/"service_cycle48.py"),helper=digest(HERE/"service_post48.py"),
        design="CPU diagnostic only. On 391 native failures without repeated observation, measure all 7 alternative commands on all 15233 states. Reuse 19270 measured alternatives and 1446 additional T-junction commands. Exactly 85915 new physical continuations by the frozen network of 144. Check every additional win from the start. No training on assessment or run-time intervention."))
    net=policy(actor,"cpu")
    value=r.copy()
    extra=wanted&~old&~via_fork
    hashes={}
    parents=[]
    counts=defaultdict(Counter)
    gap=z["q"].max(1,keepdims=True)-z["q"]
    assert gap.shape==extra.shape
    for n,item in enumerate(cases,1):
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
        ct=Counter(maps=1,positions=len(idx),known=int(old[idx].sum()),junction=int(via_fork[idx].sum()))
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
        before=item["values"]["rescue"]
        interim=int((r[idx]>0.).any())
        success=wanted[idx]&(value[idx]>0.)
        solved=int(success.any())
        assert before<=interim<=solved and before==int((r[idx][old[idx]]>0.).any())
        ct.update(initial=before,after_fork=interim,solved=solved,new_overall=solved-before,new_over_fork=solved-interim,
            wins=int(success.sum()),sites=int(success.any(1).sum()),first=int(success[0].any()))
        if solved:
            positions=np.flatnonzero(success.any(1))
            ct.update(first_success=int(positions[0]),last_success=int(positions[-1]))
        parents.append(dict(index=i,task=row["task_id"],counts=ct))
        for k in ("all",t["status"]):counts[k].update(ct)
        if n%10==0:print(n,dict(counts["all"]),flush=True)
    ct=counts["all"]
    assert ct["maps"]==391 and ct["additional"]==85915 and ct["known"]==19270 and ct["junction"]==1446
    assert ct["initial"]==175 and ct["positions"]==15233
    assert ct["solved"]==175+ct["new_overall"] and ct["solved"]==ct["after_fork"]+ct["new_over_fork"]
    f=OUT/"returns.npy"
    if not f.exists():
        temp=OUT/"returns-tmp.npy"
        np.save(temp,value)
        temp.replace(f)
    course.register(OUT/"parents.json",parents)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),data=digest(f),counts=counts,files=hashes,
        records=digest(OUT/"parents.json"),limits="All alternatives on the 391 native train failures without a repeated public observation. A single substitution with otherwise unchanged policy."))
    assert np.array_equal(verified().numpy(),value)
    print(dict(ct),flush=True)

if __name__=="__main__":main()
