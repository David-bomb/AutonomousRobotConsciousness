"""Fit latent destinations on T01 with equal geometry weight."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from data import HERE, RUNS, TRAIN, append, bank, sha, write
from policy_impl import Ranker


def load():
    folder=RUNS/"Y01D"
    ready=json.loads((folder/"ready.json").read_text(encoding="utf-8"))
    shards=[]
    for name,digest in sorted(ready["sha256"].items()):
        p=folder/name
        if sha(p)!=digest:
            raise ValueError(f"{name} changed")
        with np.load(p) as f:
            shards.append(dict(f))
    width=max(s["x"].shape[1] for s in shards)
    result={}
    for key in shards[0]:
        values=[]
        for shard in shards:
            a=shard[key]
            if a.ndim>1 and a.shape[1]<width:
                pad=[(0,0)]*a.ndim
                pad[1]=(0,width-a.shape[1])
                a=np.pad(a,pad)
            values.append(a)
        result[key]=np.concatenate(values)
    return result


def tensor_inputs(data,idx,alternate=False):
    return [torch.as_tensor(data[key][idx],device="cuda") for key in
            ("alternative" if alternate else "x","kinds","valid")]


def mean_by_geometry(values,cases):
    sums=np.bincount(cases,weights=values)
    counts=np.bincount(cases)
    return float((sums[counts>0]/counts[counts>0]).mean())


@torch.no_grad()
def evaluate(net,data,idx,alternate=False):
    losses,correct=[],[]
    for start in range(0,len(idx),256):
        chosen=idx[start:start+256]
        score=net(*tensor_inputs(data,chosen,alternate))
        target=torch.as_tensor(data["label"][chosen],device="cuda")
        losses.extend(F.cross_entropy(score,target,reduction="none").cpu().tolist())
        correct.extend((score.argmax(-1)==target).cpu().tolist())
    losses,correct=np.array(losses),np.array(correct)
    baseline=data["baseline"][idx]==data["label"][idx]
    metrics={}
    for name,keep in (("all",np.ones(len(idx),bool)),("start",data["source"][idx]==0),
                      ("witness",data["source"][idx]==1),("g05",data["source"][idx]==2)):
        if not keep.any():
            continue
        cases=data["case"][idx][keep]
        metrics[name]=dict(rows=int(keep.sum()),geometries=len(np.unique(cases)),loss=mean_by_geometry(losses[keep],cases),
                           accuracy=mean_by_geometry(correct[keep],cases),g05=mean_by_geometry(baseline[keep],cases),
                           estimated_start=mean_by_geometry(data["estimated_start"][idx][keep],cases),
                           any_service=mean_by_geometry(data["services"][idx][keep]>0,cases))
    return metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("Y02P","Y02T","Y02A"))
    tag=parser.parse_args().tag
    out=RUNS/tag
    out.mkdir(parents=True,exist_ok=False)
    data=load()
    held=np.flatnonzero(data["held"])
    splits=json.loads((RUNS/"Y-SPLIT0/split.json").read_text(encoding="utf-8"))
    role={name:n for n,key in enumerate(("fit","tune","held")) for name in splits[key]}
    roles=np.array([role[row["name"]] for row in bank(TRAIN)])[data["case"]]
    if not np.array_equal(roles==2,data["held"].astype(bool)):
        raise ValueError("held geometry mismatch")
    fit=np.flatnonzero(roles==0)
    tune=np.flatnonzero(roles==1)
    pool={}
    for idx in fit:
        pool.setdefault(int(data["case"][idx]),[]).append(idx)
    cases=sorted(pool)
    if (len(cases),len(np.unique(data["case"][tune])),len(np.unique(data["case"][held])))!=(6800,400,800):
        raise ValueError("unexpected whole-geometry split")
    torch.manual_seed(41002)
    net=Ranker().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    rng=np.random.default_rng(41002)
    write(out/"inputs.json",dict(tag=tag,source=sha(HERE/"fit.py"),data=sha(RUNS/"Y01D/ready.json"),
                                 seed=41002,gpu=torch.cuda.get_device_name(),examples=len(data["case"])))
    if tag=="Y02A":
        net.load_state_dict(torch.load(RUNS/"Y02T/frozen.pt",weights_only=True,map_location="cuda"))
        write(out/"result.json",evaluate(net,data,held,True))
        return
    def update(size):
        chosen=rng.choice(cases,size=size)
        idx=np.array([rng.choice(pool[int(i)]) for i in chosen])
        args=tensor_inputs(data,idx)
        logits=net(*args)
        y=torch.as_tensor(data["label"][idx],device="cuda")
        loss=F.cross_entropy(logits,y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        return float(loss.detach()),args,logits.detach()
    if tag=="Y02P":
        weights=[p.detach().clone() for p in net.parameters()]
        loss,args,old=update(128)
        with torch.no_grad():
            dp=float((net(*args).softmax(-1)-old.softmax(-1)).abs().max())
            dw=max(float((p-q).abs().max()) for p,q in zip(net.parameters(),weights))
        write(out/"pilot.json",dict(weights=dw,probabilities=dp,loss=loss,peak=torch.cuda.max_memory_reserved()))
        if min(dw,dp)<=0:
            raise RuntimeError("no supervised GPU update")
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
        return
    checkpoint=torch.load(RUNS/"Y02P/resume.pt",map_location="cuda",weights_only=True)
    net.load_state_dict(checkpoint["net"])
    opt.load_state_dict(checkpoint["opt"])
    rng.bit_generator.state=checkpoint["rng"]
    best=float("inf")
    for epoch in range(1,33):
        left=len(cases)-(128 if epoch==1 else 0)
        losses=[]
        while left:
            n=min(128,left)
            loss,_,_=update(n)
            losses.append(loss)
            left-=n
        result=dict(epoch=epoch,loss=float(np.mean(losses)))
        if epoch%4==0:
            result["tune"]=evaluate(net,data,tune)
            value=result["tune"]["all"]["loss"]
            if value<best:
                best=value
                torch.save(net.state_dict(),out/"frozen.pt")
                write(out/"selection.json",dict(epoch=epoch,loss=value))
        append(out/"epochs.jsonl",result)
    net.load_state_dict(torch.load(out/"frozen.pt",map_location="cuda",weights_only=True))
    write(out/"held.json",evaluate(net,data,held))


if __name__=="__main__":
    main()
