"""Выбрать переносимые группы весов по совпадению с целыми выигрышными учебными поездками."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
import numpy as np
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy
from service_proof46 import OUT as PROOF,SOURCE,CACHE
from service_single46_training import OUT as SINGLE
from service_tiers46 import OUT as TIERS,COLUMNS
from service_wall45_transfer import ARMS as COLS

OUT=HERE/"transfer46"
GROUPS={"wall":COLS["wall"],"station":COLS["service"],"move":list(range(615,623)),"outcome":[624,625],"initial":[623,626]}
STEPS=(32,128,512)
ONLINE_COLS=list(range(512,544))
DONORS={**{key:TIERS/key for key in ("hard","middle","easy","all")},**{key:SINGLE/key for key in ("solo","initial","later")}}
N=2873

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=GROUPS,online_columns=ONLINE_COLS,
        original=digest(CACHE/"result.json"),verified=digest(PROOF/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_tiers46.py","service_single46_training.py","service_proof46.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        donors={key:{str(s):digest(p/str(s)/"weights.pt") for s in STEPS} for key,p in DONORS.items()},
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Weight synthesis only. From each of seven trained arms in 124 and 125 take each budget and each of 31 nonempty unions of five groups of the 38 incoming columns. All remaining weights from frozen 46. Score all combinations only by complete successful training tapes exactly matched in hidden-input replay. Shared frozen CNN required. Exact tape matching is a lower estimate, not the actual success metric. Select largest gained minus lost, then largest gained, fewer changed coefficients and earlier. One per arm plus one global with quarter weight on loss, deduplicate identical tensors. Direct unchanged control. All nominees run in standard online GRPO with only 32 local CNN columns. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def load():
    chunks=[]
    for d in (CACHE,PROOF):
        src=read(d/"result.json")
        assert digest(d/"registration.json")==src["registration"] and read(d/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
        parts=[]
        for f,h in src["files"].items():
            assert digest(d/f)==h
            with np.load(d/f,allow_pickle=False) as t:
                if d==CACHE:
                    won=t["won"]
                    if not won.any():continue
                    pos=t["step"][won]
                    begins=np.flatnonzero(pos==0)
                    assert begins[0]==0
                    lengths=np.diff(np.r_[begins,len(pos)])
                    ids=(8*t["index"][won]+t["g"][won])[begins]
                    assert np.array_equal(np.repeat(ids,lengths),8*t["index"][won]+t["g"][won])
                    parts.append((t["head"][won],t["action"][won],lengths,ids))
                else:parts.append(tuple(t[k] for k in ("head","actions","lengths","parent")))
        chunks.append(tuple(np.concatenate(v) for v in zip(*parts)))
    assert len(chunks[0][3])==N and len(chunks[1][3])==1050
    assert len(set(chunks[0][3]))==N and set(chunks[0][3]).isdisjoint(chunks[1][3])
    x,a,l,p=(np.concatenate(v) for v in zip(*chunks))
    assert len(x)==len(a)==int(l.sum()) and np.all(l>0)
    return torch.from_numpy(x),a,np.cumsum(l)-l,p

def merge(base,donor,mask):
    cols=[c for k,key in enumerate(GROUPS) if mask&(1<<k) for c in GROUPS[key]]
    sd={**base}
    name="head.0.weight"
    sd[name]=base[name].clone()
    sd[name][:,cols]=donor[name][:,cols]
    count=int((sd[name]!=base[name]).sum())
    return sd,count

@torch.no_grad()
def score(net,bank):
    x,a,start,ids=bank
    wrong=net.head(x).argmax(1).cpu().numpy()!=a
    ok=np.add.reduceat(wrong.astype(np.int32),start)==0
    assert len(np.unique(ids[ok]))==ok.sum()
    return dict(gained=int(ok[N:].sum()),lost=int((~ok[:N]).sum()),held=int(ok.sum()),original=int((ok&(ids%8==0)).sum()),
                changed_commands=int(wrong[:150261].sum()),restored_commands=int((~wrong[150261:]).sum()))

def check():
    torch.set_num_threads(1)
    assert sorted(c for group in GROUPS.values() for c in group)==sorted(COLUMNS) and len(set(COLUMNS))==38
    bank=load()
    base=state(SOURCE)
    net=policy(SOURCE/"weights.pt","cpu")
    baseline=score(net,bank)
    assert baseline["gained"]==baseline["lost"]==baseline["changed_commands"]==0 and baseline["original"]==361
    with patch.object(window,"COLUMNS",COLUMNS):
        changes={}
        for arm,path in DONORS.items():
            for n in STEPS:
                sd=state(path/str(n))
                count=window.diff(base,sd)
                assert count>0
                merged,k=merge(base,sd,31)
                assert count==k and all(torch.equal(v,merged[name]) for name,v in sd.items())
                assert sum(merge(base,sd,1<<j)[1] for j in range(5))==k
                changes[arm+str(n)]=count
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),baseline=baseline,rows=len(bank[1]),
        tapes=len(bank[3]),combinations=31*len(changes),changed=changes))
    print(read(OUT/"check.json"),flush=True)

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def rank(p,scale=1.):
    return p["gained"]-scale*p["lost"],p["gained"],-p["changed"],-p["source_step"]

def screening():
    if (OUT/"screening.json").exists():return read(OUT/"screening.json")
    x,a,j,ids=load()
    bank=x.cuda(),a,j,ids
    net=policy(SOURCE/"weights.pt","cuda")
    reference=score(net,bank)
    assert abs(reference["held"]-N)<=2 and reference["changed_commands"]<=2
    base=state(SOURCE)
    results=[]
    for arm,path in DONORS.items():
        for step in STEPS:
            donor=state(path/str(step))
            for mask in range(1,32):
                sd,k=merge(base,donor,mask)
                if k==0:continue
                net.load_state_dict(sd)
                results.append(dict(input=arm,source_step=step,mask=mask,changed=k,**score(net,bank)))
    picks=[max((p for p in results if p["input"]==k),key=rank) for k in DONORS]
    extra=max(results,key=lambda p:rank(p,.25))
    if extra not in picks:picks.append(extra)
    course.register(OUT/"screening.json",dict(results=results,reference=reference,picks=picks))
    return read(OUT/"screening.json")

def nominate():
    results=[]
    seen=[]
    base=state(SOURCE)
    votes=screening()
    for data in [dict(input="direct",source_step=0,mask=0,changed=0,**votes["reference"])]+votes["picks"]:
        arm=data["input"]
        n=data["source_step"]
        mask=data["mask"]
        sd=merge(base,state(DONORS[arm]/str(n)),mask)[0] if n else base
        if any(torch.equal(v,sd["head.0.weight"]) for v in seen):continue
        seen.append(sd["head.0.weight"])
        tag=arm+str(n)+"x"+str(mask) if n else arm
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=data,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda")
        net.load_state_dict(sd)
        s=head.evaluate(net,folder,cfg)
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=data,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    nominees={f'transfer46-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"dual46/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with restrict():
        if not (OUT/"nominations.json").exists():nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>46:
            for b in ONLINE:
                for tag in dict.fromkeys(("transfer46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
