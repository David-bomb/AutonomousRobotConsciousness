"""Покартные контрасты, независимые разности тензоров и членство train в назначенных разбиениях."""
from collections import Counter
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repeat_dev import RESULTS,rows,sha,paired,keyed,save

def read(p):
    return json.loads(p.read_bytes())

def load(p):
    return torch.load(p,weights_only=True,map_location="cpu")

def compare(arm):
    r=arm/"runs"
    ev=arm/"evaluation"
    receipt=read(ev/"intake.json")
    out=ev/receipt["run"]
    final=keyed(rows(out/"outcomes.jsonl"))
    weights=RESULTS/receipt["weights"]
    references={}
    excluded=[]
    diag={}
    if arm.name=="E-0027":
        epoch=read(r/"Q02T/selected.json")["epoch"]
        stages=[r/"Q00-r1/initial.pt",r/"Q02T"/f"e{epoch}.pt",weights]
        references={"Q00":r/"Q00-r1/dev.jsonl","Q03":r/"Q03/dev.jsonl","Q06":r/"Q06/dev.jsonl"}
        train=[v for part in ["Q04P","Q04T"] for p in (r/part).glob("episodes-*.json") for v in read(p)]
        excluded=read(r/"Q01/split.json")["hold"]
        assert len(train)==120 and len(excluded)==20
        source=keyed(rows(RESULTS/receipt["reference"]))
        for family in {v["family"] for v in source.values()}:
            group=[v for v in source.values() if v["family"]==family]
            diag[family]=dict(admitted_maps=sum("1" in v["gate"] for v in group),
                changed_maps=sum(v["moves"]!=v["h11"] for v in group),
                changes=sum(sum(a!=b for a,b in zip(v["moves"],v["h11"],strict=True)) for v in group))
    elif arm.name=="E-0028":
        stages=[r/"RG01/head.pt",weights]
        references={s:r/s/"dev.jsonl" for s in ("RG00","RG01","RG04")}
        train=rows(r/"RG02P/train.jsonl")+rows(r/"RG02T/train.jsonl")
        assert len(train)==64
        source=keyed(rows(RESULTS/receipt["reference"]))
        counts=Counter()
        for v in source.values():
            counts.update(v["same_view"])
        diag["same_view"]=dict(counts)
        for family in {v["family"] for v in source.values()}:
            group=[v for v in source.values() if v["family"]==family]
            diag[family]=dict(admitted_maps=sum("1" in v["admit"] for v in group),
               active_maps=sum("1" in v["active"] for v in group),
               changed_maps=sum(v["moves"]!=v["base"] for v in group),
               changes=sum(sum(a!=b for a,b in zip(v["moves"],v["base"],strict=True)) for v in group))
    elif arm.name=="E-0029":
        tag=read(r/"O01s-selected.json")["tag"]
        stages=[r/"before.pt",r/"supervised.pt",weights]
        references={s:r/(s+"-dev.jsonl") for s in ("O00",tag,"O03t","O03p")}
        train=rows(r/"O02-train.jsonl")
        excluded=[v["name"] for v in rows(r/"O01d-trips.jsonl") if v["split"]=="diagnostic"]
        assert len(train)==192 and excluded
        g05=load(RESULTS/"E-0021/conditional/runs/dagger-frozen.pt")
        for stage in stages:
            tensors=load(stage)
            assert all(torch.equal(value,tensors["legacy."+key]) for key,value in g05.items())
        diag["type_vs_point"]=paired(keyed(rows(references["O03p"])),keyed(rows(references["O03t"])))
        for s in ("O03t","O03p"):
            counts=Counter()
            for v in rows(references[s]):
                for address,typed,full,kbase,kfull,abase,atyped,afull,n in v["counterfactual"]:
                    counts["steps"]+=1
                    counts["multi_original_type"]+=int(kbase!=0 and n>=2)
                    counts["changed_station_within_type"]+=int(address!=typed)
                    counts["changed_command_within_type"]+=int(abase!=atyped)
            diag[s]=dict(counts)
    else:
        raise ValueError(arm)
    trainbank=RESULTS/"E-0020/train-extra/train.jsonl"
    assert sha(trainbank)=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
    domain={v["name"] for v in rows(trainbank)}
    names={v["name"] for v in train}
    assert names<=domain and not names.intersection(excluded) and not names.intersection(final)
    pairs={name:paired(keyed(rows(path)),final) for name,path in references.items()}
    delta={}
    for left,right in zip(stages,stages[1:]):
        a,b=load(left),load(right)
        assert a.keys()==b.keys()
        delta[str(left.relative_to(r))+" -> "+str(right.relative_to(r))]={k:float((v.double()-a[k].double()).abs().max()) for k,v in b.items()}
    summary=dict(pairs=pairs,diagnostics=diag,max_abs_tensor_delta=delta,train_rows=len(train),unique_train=len(names),
                 excluded_count=len(set(excluded)),excluded_in_rl=0,
                 checksums={p.relative_to(RESULTS).as_posix():sha(p) for p in [*stages,*references.values()]})
    save(out/"comparison.json",summary)
    print(receipt["run"],[(k,v["n_before"],v["n_after"],v["gained"],v["lost"],v["changed"]) for k,v in pairs.items()],
          [(k,max(x.values())) for k,x in delta.items()])
    if arm.name=="E-0028":print(diag["same_view"],diag["rings"])

if __name__=="__main__":
    compare(RESULTS/sys.argv[1])

