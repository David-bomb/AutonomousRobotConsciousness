"""Recover exact registered preparation inputs without training or selecting a new winner."""
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
from types import SimpleNamespace
import json
from core108 import I,D,F,H,G,N,Q,BR,read,sha,digest,pinned,check,bind,name,pack,registered,extract,SEED
from impact108 import M
import numpy as np
import torch

torch.set_num_threads(1)
Y=F/"paired-policy-student"
X=F/"achieved-goal-diversity"
S=F/"service-positive-preparation"
T=F/"side-passage-student"
A=F/"second-policy-decisions"
Z=F/"achieved34-train"
U=F/"family-frontier/train.json"
FAM={r["task_id"]:r["family"] for r in read(pinned(U))["native"]}
INDEX=read(I/"witness.json")
LOG={}
def log(p,expected=None):
    f=digest(p)
    if expected is not None:check(f==expected,name(p))
    LOG[name(p)]=f
    return f

def load(path):
    log(path)
    return torch.load(path,weights_only=True,map_location="cpu")

def state(root,arm,step):
    home=root/arm/"models/warm"
    ck=load(home/"state.pt")
    check(ck["step"]==step and all(int(v["step"])==step for v in ck["adam"]["state"].values())
        and len(ck["adam"]["state"])==10 and ck["registration"]==log(root/arm/"registration.json"),"State "+name(root))
    weights=load(home/str(step)/"weights.pt")["state"]
    check(all(torch.equal(t,weights[k]) for k,t in ck["net"].items()),"Final state")
    return ck

def routine(script,code,func,**scope):
    log(script,code)
    env=dict(np=np,blake2b=hashlib.blake2b,**scope)
    extract(script.read_text("utf-8-sig"),[func],env)
    return env[func]

def meta(p):
    log(p)
    return read(p)

def online(root,arm,origin,expected):
    info=meta(root/"nominations.json")["nominees"][arm]
    step=info["step"]
    check(step==expected,"Prep step")
    p=root/arm/"models/warm"/str(step)
    h=log(p/"weights.pt")
    check(meta(p/"summary.json")["weights"]==h,"Nominee")
    runs=meta(root/"complete.json")["outcomes"][arm]
    job=F/"runs"/f"grpo-g4-{origin}-s95002-elite-transfer"
    tape=(job/"groups.jsonl").read_bytes().splitlines(keepends=True)
    stats=[]
    for r in runs:
        home=job/str(r["budget"])
        cfg=meta(home/"config.json")
        s=meta(home/"summary.json")
        x=cfg["config"]
        check(cfg["initial"]==x["source_weights"]==h and s["config"]==x and x["seed"]==95002 and
            x["method"]=="grpo" and x["group"]==4 and x["starts_per_batch"]==16,"Transfer")
        check(r["weights"]==s["weights"]==log(home/"weights.pt") and s["dev"]==r["dev"] and
            s["commands"]==r["commands"] and s["updates"]==2*s["groups"]==r["updates"],"Summary")
        prefix=b"".join(tape[:s["groups"]])
        row=json.loads(tape[s["groups"]-1])
        check(row["commands"]==s["commands"] and row["updates"]==s["updates"] and row["group"]==s["groups"],"Tape")
        stats.append(dict(**r,groups=s["groups"],prefix=sha(prefix)))
    return dict(prep=step,source=h,folder=name(job),thresholds=stats)

def strata(root):
    data=meta(root/"data.json")
    by=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    total=0
    for v in data["shards"]:
        tid=v["task"]
        p=root/"shards"/(tid+".npz")
        log(p,v["sha"])
        log(p.with_suffix(".json"),v["receipt"])
        tags=read(p.with_suffix(".json"))["tags"]
        check(len(tags)==v["states"],"Labels")
        for t in tags:
            k="anchor" if t["kind"]=="anchor" else t["winner"]
            by[k][FAM[tid]][tid].append(total)
            total+=1
    return total,{k:[[p[t] for t in sorted(p)] for _,p in sorted(f.items())] for k,f in by.items()}

def paired():
    spec=meta(Y/"training-registration.json")
    reg=meta(Y/"data-registration.json")
    check(spec["collected"]==digest(Y/"data-registration.json") and spec["donor"]==reg["sources"]["new"]==M["R34"]["sha256"]
        and reg["sources"]["old"]==M["R28"]["sha256"] and spec["native"]==log(N/"data.json")
        and spec["preparer"]==sha(registered("elite_initializer.py").encode()),"Paired")
    n=read(N/"data.json")["states"]
    for k in ("R28","R34"):
        log(BR[k]/"65536/weights.pt",M[k]["sha256"])
    check(meta(Y/"hard/registration.json")==dict(arm="hard",common=digest(Y/"training-registration.json"),data=digest(Y/"data.json")),"Packed pairs")
    ns=dict(np=np,BATCH=96)
    extract(registered("elite_initializer.py"),["draw"],ns)
    pair=routine(F/"paired_policy_student.py",spec["driver"],"draw",base_draw=ns["draw"])
    s=meta(T/"registration.json")
    check(s["old_sampler"]==spec["driver"] and s["anchors"]==log(A/"data.json") and s["source"]==M["S37"]["sha256"],"S38")
    check(meta(A/"data-registration.json")["weights"]==dict(old=M["H33"]["sha256"],new=M["S37"]["sha256"]),"H33 and S37")
    check(meta(F/"paired-orientation-student/registration.json")["paired"]==digest(Y/"training-registration.json"),"S37")
    side=routine(F/"side_passage_student.py",s["driver"],"draw",paired=SimpleNamespace(draw=pair))
    ts=meta(T/"data.json")
    log(T/"native-states.npz",ts["file"])
    by={True:defaultdict(list),False:defaultdict(list)}
    for j,v in enumerate(ts["parents"]):by[v["helpful"]][v["family"]].append(j)
    sidebucket=[[d[k] for k in sorted(d)] for d in (by[True],by[False])]
    ids=meta(N/"data-registration.json")["parents"]
    families=defaultdict(list)
    for i,tid in enumerate(ids):families[FAM[tid]].append(i)
    nf=[v for k,v in sorted(families.items())]
    keys=[]
    for i,chunk in enumerate(read(N/"data.json")["shards"]):
        p=N/"data"/f"{i:02d}.npz"
        log(p,chunk["sha"])
        with np.load(p,allow_pickle=False) as z:keys.extend((z["parent"].astype(np.int32)*8+z["orientation"]).tolist())
    nb=np.flatnonzero(np.r_[True,np.diff(keys)!=0,True])
    check(len(keys)==n and len(nb)==8*len(ids)+1,"Native boundaries")
    panels={}
    for root,arm,labels in ((Y,"hard",Y),(T,"prior",A)):
        width,groups=strata(labels)
        opts=(nf,nb,n,groups)
        rng=np.random.default_rng(SEED)
        tape=hashlib.sha256()
        touched=Counter()
        used=set()
        mark=None
        for step in range(1,2049):
            if root==Y:
                a=pair(rng,opts,None)
                used.update(a[48:].tolist())
                if step==128:mark=True
            else:
                a=side(rng,(opts,n+width,sidebucket),None)
                for j in (a[72:]-n-width)//8:touched[ts["parents"][j]["task"]]+=1
            tape.update(a.astype("<i8").tobytes())
        ck=state(root,arm,2048)
        check(ck["rng"]==rng.bit_generator.state,"Sampler RNG "+name(root))
        panels[root.name]=dict(index_sha=tape.hexdigest(),labels=width,unique_labels=len(used),strata={
            k:sum(len(x) for f in fam for x in f) for k,fam in groups.items()},state=digest(root/arm/"models/warm/state.pt"))
        if root==T:
            selected={t:touched[t] for t in INDEX["decisions"]}
            panels[root.name].update(exposure=selected,used=sum(selected.values()),all_selected=sum(touched.values()),
                nonzero=sum(n>0 for n in selected.values()),trainer_sha_current=digest(F/"elite_budget_checkpoint.py"),trainer_sha_registered=s["trainer"])
    return panels

def main():
    result=paired()
    for folder,arm,prefix,step in ((Y,"hard","suffix-policy-hard",2048),(X,"all-extra","goal-count-all-extra",16384),
        (S,"safe","service-pos-safe",12288),(S,"hard","service-pos-hard",16384)):
        result[prefix]=online(folder,arm,prefix,step)
    print(result[T.name]["used"],result[T.name]["nonzero"],result[Y.name],flush=True)
    bind(I/"next.json",dict(script=digest(Path(__file__)),index=digest(I/"witness.json"),inputs=result,sha=LOG,
       limit="Registered draw reconstruction tied to final RNG and SHA-256. No legacy per-batch tape, no new training."))
if __name__=="__main__":main()
