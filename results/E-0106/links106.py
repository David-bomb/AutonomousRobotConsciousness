"""Read-only dependency inventory. No policy forward passes or optimization."""
from pathlib import Path
from collections import defaultdict
from generations import bind, require, read, pack, sha
from runtime106 import ROOT, D, F, MAN, BRANCH, pinned, digest
from material106 import R2, check_w28, merge, changes, short


def check():
    import torch
    torch.set_num_threads(1)
    receipts={}
    def track(p):
        key=p.relative_to(D).as_posix()
        if key in MAN["files"]:
            pinned(p)
        receipts[key]=digest(p)
        return p
    def load(p):
        return read(track(F/p))
    def state(p,h):
        path=track(F/p)
        require(digest(path)==h,"Wrong weights "+p)
        return torch.load(path,weights_only=True,map_location="cpu")["state"]
    originals={b["weights"]:dict(branch=n,budget=b["threshold"])
               for n,v in MAN["runs"].items() for b in v["closed"]}
    require(len(originals)==17,"Number of historical weights")
    par=load("module-merge/registration.json")
    parents=[state(f"runs/{p}/131072/weights.pt",h) for p,h in zip(par["parents"],par["weights"],strict=True)]
    hd25,grad,hr2=par["weights"]
    require(originals[hr2]==dict(branch=R2,budget=131072),"R2 anchor")
    require(load("leader-transfer/registration.json")["weights"]==hr2,"Distance24")
    pair=load("leader-overlap/registration.json")
    mean=load("mean-initialization/registration.json")
    m=load("mean-transfer/registration.json")
    require([hr2,grad]==pair["weights"]==mean["weights"]==m["parents"],"Mean parents")
    require(mean["alpha"]==[.5,.5],"Mean coefficients")
    mean_net=state("mean-initialization/weights.pt",m["weights"])
    merge_train=load("module-merge/train-result.json")
    merged=load("module-merge/nomination.json")
    require(merge_train["selected"]=="AMA" and merged["parent"]=="module-merge/candidates/AMA","Hybrid")
    ama=state("module-merge/candidates/AMA/weights.pt",merged["weights"])
    require(set(mean_net)==set(ama)==set(parents[0]) and len(ama)==10,"Layer count")
    for k in ama:
        a,b,c=(v[k] for v in parents)
        require(torch.equal(mean_net[k],((c.double()+b.double())/2).to(a.dtype)),"Mean mismatch")
        expected=((a.double()+b.double()+c.double())/3).to(a.dtype) if k.startswith("head.0.") else a
        require(torch.equal(ama[k],expected),"Merge mismatch")
    init={**originals,m["weights"]:dict(branch="mean22",budget=0),merged["weights"]:dict(branch="AMA",budget=0)}
    source_list=load("native-exposure/snapshot-list.json")
    banks={Path(r["summary"]).parents[1].name for r in source_list["cutoffs"]}
    refs=defaultdict(list)
    all_configs={}
    missing=[]
    for p in sorted((F/"runs").glob("*/*/config.json")):
        name=p.relative_to(F).as_posix()
        b=p.parent.parent.name
        config=read(p)
        all_configs[name]=digest(p)
        if not (p.parent/"summary.json").exists():
            missing.append(name)
        if config["initial"] not in init:
            continue
        track(p)
        target=init[config["initial"]]
        summary=read(track(p.parent/"summary.json"))
        refs[target["branch"]].append(dict(parent=target["budget"],run=name,
                   initial=config["initial"],in_w28_index=b in banks,dev=summary["dev"],weights=summary["weights"]))
    leaders=[Path(r["run"]).parents[1].name for r in refs[R2] if r["in_w28_index"]]
    require(len(leaders)==2 and len(refs)==3,"Unexpected descendants")
    d25=load("runs/"+par["parents"][0]+"/131072/config.json")
    selector="greedy-retry/decisions/uniform-diagnostic.json"
    require(d25["initial"]==MAN["donor"]["sha256"]==load("greedy-retry/registration.json")["donor"] and
            d25["config"]["selection_sha"]==digest(track(F/selector)) and load(selector)=={"eligible":[]} and
            d25["config"]["family_bank"]==MAN["protocol"]["train"],"D25")
    w28=load("elite-initialization/registration.json")
    wdata=load("elite-initialization/data-registration.json")
    a26=load("achieved-elite/registration.json")
    adata=load("achieved-elite/data-registration.json")
    warm=F/"elite-initialization/models/warm"
    require(hd25==w28["initial_warm"] and wdata["archive"]==digest(track(F/"native-exposure/success-inventory.json"))
            and w28["data"]==adata["original"]==digest(track(F/"elite-initialization/data.json")),"W28 data")
    require(a26["start_weights"]==digest(track(warm/"8192/weights.pt")) and
            a26["start_state"]==digest(track(warm/"state.pt")) and a26["start_updates"]==8192 and
            a26["data_registration"]==digest(track(F/"achieved-elite/data-registration.json")) and
            adata["bank"]==digest(track(F/"achieved-goals/train.json")) and
            adata["source"]==MAN["runs"][R2]["used"]["tape_prefix"],"A26")
    bank={r["task_id"]:r for r in load("family-frontier/train.json")["native"]}
    candidates,old=check_w28(bank)
    exclude={n:{} for n in leaders}
    zeros=merge(candidates,exclude)
    combined=merge(candidates,{**exclude,BRANCH:{},R2:{}})
    isolated=merge(candidates,{BRANCH:{},R2:{}})
    out=dict(script=digest(Path(__file__)),files=receipts,over_initial_sha=dict(configs=len(all_configs),
        unclosed=missing,index=sha(pack(all_configs)),examined=list(originals.values()),consumers=refs),
        synthesized_exact_tensors=dict(mean22=m["weights"],AMA=merged["weights"]),
        warm=dict(D25=hd25,base=d25["initial"],uniform=d25["config"]["selection_sha"],
                  W28=a26["start_weights"],Adam=a26["start_state"],updates=8192,R2_tape=adata["source"]),
        transfer_tapes={n:{tid:v["commands"] for tid,v in candidates[n].items()} for n in leaders},
        omission_of_two_weight_children=dict(historical=changes(old,zeros),without_family_pair=changes(isolated,combined)),
        scope="Direct initial file hash in E-0103/runs and two known syntheses. Omitting unchanged tapes is not retraining the children.")
    bind(ROOT/"links.json",out)
    print(len(all_configs),missing,{k:len(v) for k,v in refs.items()},short(changes(old,zeros)),short(changes(isolated,combined)))


if __name__=="__main__":
    check()
