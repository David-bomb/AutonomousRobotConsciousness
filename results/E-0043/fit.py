import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from common import HERE, RUNS, TRAIN, Y, append, bank, sha, write
from policy_impl import NeedNet


def load():
    d=Y/"Y01D";n=RUNS/"U01d"
    dx=json.loads((d/"ready.json").read_text(encoding="utf-8"))
    ny=json.loads((n/"ready.json").read_text(encoding="utf-8"))
    if ny["source"]!=sha(d/"ready.json"):raise ValueError("features changed")
    xs=[]
    for name,pin in sorted(dx["sha256"].items()):
        if sha(d/name)!=pin or sha(n/name)!=ny["sha256"][name]:raise ValueError(name)
        with np.load(d/name) as f,np.load(n/name) as y:
            s={k:f[k] for k in ("x","kinds","valid","source","case")}
            s.update(dict(y));xs.append(s)
    width=max(s["x"].shape[1] for s in xs)
    result={}
    for key in xs[0]:
        values=[]
        for s in xs:
            a=s[key]
            if a.ndim>1 and a.shape[1]<width:
                pad=[(0,0)]*a.ndim;pad[1]=(0,width-a.shape[1]);a=np.pad(a,pad)
            values.append(a)
        result[key]=np.concatenate(values)
    split=json.loads((Y/"Y-SPLIT0/split.json").read_text(encoding="utf-8"))
    lookup={name:i for i,k in enumerate(("fit","tune","held")) for name in split[k]}
    rows=bank(TRAIN)
    result["role"]=np.array([lookup[r["name"]] for r in rows])[result["case"]]
    sub=set(json.loads((Y/"Y01L/split.json").read_text(encoding="utf-8"))["g05_held"])
    result["diagnostic"]=np.array([r["name"] in sub for r in rows])[result["case"]]
    return result


def inputs(data,idx):
    return [torch.as_tensor(data[k][idx],device="cuda") for k in ("x","kinds","valid")]


def macro(values,cases):
    return float(np.mean([values[cases==i].mean() for i in np.unique(cases)]))


@torch.no_grad()
def evaluate(net,data,idx,prior):
    pred=[];logs=[]
    for start in range(0,len(idx),256):
        i=idx[start:start+256]
        score=net(*inputs(data,i))
        y=torch.as_tensor(data["actual"][i],device="cuda",dtype=torch.long)
        logs.extend(F.cross_entropy(score,y,reduction="none").cpu().tolist())
        pred.extend(score.argmax(-1).cpu().tolist())
    pred=np.asarray(pred);logs=np.asarray(logs);true=data["actual"][idx];cases=data["case"][idx]
    groups={"all":np.ones(len(idx),bool),"start":data["source"][idx]==0,"witness":data["source"][idx]==1,
            "g05":data["source"][idx]==2,"outside_paired_panel":~data["diagnostic"][idx]}
    stats={}
    for k,m in groups.items():
        if not m.any():continue
        stats[k]=dict(rows=int(m.sum()),maps=len(np.unique(cases[m])),accuracy=macro((true==pred)[m],cases[m]),
                      modal=macro((true==np.argmax(prior))[m],cases[m]),loss=macro(logs[m],cases[m]),
                      modal_loss=macro(-np.log(prior[true[m]]),cases[m]))
    boundary={}
    for k,bit in (("fuel_budget",1),("repair_budget",2)):
        delta=data["length"][idx]-data[k][idx]
        error=((true&bit)!=(pred&bit))
        part={}
        for tag,m in (("below5",delta < -5),("minus5to1",(delta>=-5)&(delta<0)),("equal",delta==0),
                      ("plus1to5",(delta>0)&(delta<=5)),("above5",delta>5)):
            part[tag]=dict(rows=int(m.sum()),maps=len(np.unique(cases[m])),errors=int(error[m].sum()),
                           maps_with_errors=len(np.unique(cases[m&error])))
        boundary[k]=part
    stats["boundaries"]=boundary
    return stats


def main():
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("U02p","U02t"));tag=p.parse_args().tag
    out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    data=load();pool={}
    for i in np.flatnonzero(data["role"]==0):pool.setdefault(data["case"][i],[]).append(i)
    cases=sorted(pool);tune=np.flatnonzero(data["role"]==1);held=np.flatnonzero(data["role"]==2)
    if len(cases)!=6800 or len(np.unique(data["case"][tune]))!=400 or len(np.unique(data["case"][held]))!=800:
        raise ValueError("unexpected T01 split")
    prior=np.ones(4)
    for ids in pool.values():prior+=np.bincount(data["actual"][ids],minlength=4)/len(ids)
    prior/=prior.sum()
    rng=np.random.default_rng(43002);torch.manual_seed(43002)
    net=NeedNet().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
    write(out/"inputs.json",dict(tag=tag,train=sha(TRAIN),labels=sha(RUNS/"U01d/ready.json"),seed=43002,
                                 prior=prior.tolist(),gpu=torch.cuda.get_device_name(),code=sha(HERE/"fit.py")))
    def update(size):
        chosen=rng.choice(cases,size=size)
        idx=np.array([rng.choice(pool[i]) for i in chosen])
        args=inputs(data,idx)
        y=torch.as_tensor(data["actual"][idx],device="cuda",dtype=torch.long)
        score=net(*args)
        loss=F.cross_entropy(score,y);opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        return float(loss.detach()),args,score.detach()
    if tag=="U02p":
        weights=[p.detach().clone() for p in net.parameters()]
        loss,args,old=update(128)
        with torch.no_grad():
            dw=max(float((p-q).abs().max()) for p,q in zip(net.parameters(),weights))
            dp=float((net(*args).softmax(-1)-old.softmax(-1)).abs().max())
        write(out/"pilot.json",dict(weights=dw,probabilities=dp,loss=loss,peak=torch.cuda.max_memory_reserved()))
        if min(dw,dp)<=0:raise RuntimeError("no demonstrated supervised GPU update")
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
        return
    chk=torch.load(RUNS/"U02p/resume.pt",map_location="cuda",weights_only=True)
    net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"]);rng.bit_generator.state=chk["rng"]
    best=float("inf")
    for epoch in range(1,33):
        left=len(cases)-(128 if epoch==1 else 0);losses=[]
        while left:
            n=min(128,left);loss,_,_=update(n);losses.append(loss);left-=n
        stage=dict(epoch=epoch,loss=float(np.mean(losses)))
        if epoch%4==0:
            ev=evaluate(net,data,tune,prior);value=ev["all"]["loss"];stage["tune"]=ev
            if value<best:
                best=value;torch.save(net.state_dict(),out/"frozen.pt")
                write(out/"selection.json",dict(epoch=epoch,loss=value))
        append(out/"epochs.jsonl",stage)
    net.load_state_dict(torch.load(out/"frozen.pt",weights_only=True,map_location="cuda"))
    write(out/"held.json",evaluate(net,data,held,prior))


if __name__=="__main__":
    main()
