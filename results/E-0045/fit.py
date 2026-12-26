"""Fit cell and whole-segment probabilities on disjoint T01 geometries."""
import json
from common import RUNS, start, write, append, sha, initialise, gpu, gpu_report, pack
import numpy as np
import torch
from torch.nn import functional as F


def arrays(path):
    with np.load(path) as a:
        return {k:a[k] for k in a.files if k not in ("s","e","a","t")}


def forward(model,batch,idx,device):
    def tensor(key):
        return torch.as_tensor(batch[key][idx],device=device)
    x=tensor("x").float()
    need=tensor("need")
    count=need.sum(-1)
    logits=model.cell(x).squeeze(-1)
    logs=(F.logsigmoid(logits)*need).sum(-1)
    joint=model.joint(tensor("ctx"),logs,count)
    y=tensor("y").float()
    marginal=(F.binary_cross_entropy_with_logits(logits,tensor("cell").float(),reduction="none")*need).sum(-1)/count
    joint_loss=F.binary_cross_entropy_with_logits(joint,y,reduction="none")
    return marginal.mean()+joint_loss.mean(),logs,joint


@torch.no_grad()
def score(model,b,device,names,dump=None):
    li,lj=[],[]
    for idx in np.array_split(np.arange(len(b["y"])),(len(b["y"])+255)//256):
        _,logs,joint=forward(model,b,idx,device)
        li.extend(logs.cpu().tolist())
        lj.extend(F.logsigmoid(joint).cpu().tolist())
    logs=np.stack((li,lj),axis=1).astype(float).clip(-70,-1e-12)
    logs[b["n"]==1,1]=logs[b["n"]==1,0]
    p=np.exp(logs)
    loss=np.where(b["y"][:,None],-logs,-np.log(-np.expm1(logs)))
    brier=(p-b["y"][:,None])**2
    variable=b["n"]>1
    def aggregate(mask):
        mask=mask&variable
        maps=np.unique(b["map"][mask])
        if not len(maps):
            return dict(maps=0,segments=0)
        def means(metric):
            return np.mean([metric[mask & (b["map"]==m)].mean(axis=0) for m in maps],axis=0).tolist()
        return dict(maps=len(maps),segments=int(mask.sum()),logloss=means(loss),brier=means(brier),
                    prevalence=means(b["y"][:,None])[0])
    strata={"all":aggregate(variable)}
    if dump is not None:
        for length in (3,6):
            strata[f"length_{length}"]=aggregate(b["n"]==length)
        for support in (False,True):
            strata[f"support_{support}"]=aggregate(b["support"]==support)
        groups=[n.split("-")[-2] for n in names]
        for family in sorted(set(groups)):
            strata[family]=aggregate(np.isin(b["map"],[i for i,f in enumerate(groups) if f==family]))
        np.savez_compressed(dump,log_i=logs[:,0],log_j=logs[:,1],map=b["map"],length=b["n"],
                            support=b["support"],y=b["y"],k=b["need"].sum(1))
    return strata


def main():
    source=RUNS/"Z01D2"
    receipt=json.loads((source/"result.json").read_bytes())
    for name in receipt:
        assert receipt[name]["sha"]==sha(source/(name+".npz"))
    split=json.loads((source/"split.json").read_bytes())
    out=start("Z01PT",dict(seed=45002,epochs=12,batch=128,lr=.002,data=sha(source/"result.json")))
    net=initialise(45002)
    pack(out/"uniform.pt",net,"uniform")
    pack(out/"base.pt",net,"base")
    device=gpu()
    model=net.geometry.to(device)
    optimiser=torch.optim.Adam(model.parameters(),lr=.002)
    rng=np.random.default_rng(45002)
    b=arrays(source/"fit.npz"); tune=arrays(source/"tune.npz")
    best_loss=float("inf")
    for epoch in range(1,13):
        order=rng.permutation(len(b["y"]))
        totals=[]
        for start_at in range(0,len(order),128):
            idx=order[start_at:start_at+128]
            pilot=epoch==1 and start_at==0
            if pilot:
                initial=[p.detach().clone() for p in model.parameters()]
            loss,_,before=forward(model,b,idx,device)
            optimiser.zero_grad(); loss.backward(); optimiser.step()
            totals.append(loss.detach())
            if pilot:
                with torch.no_grad():
                    _,_,after=forward(model,b,idx,device)
                    change=max(float(torch.max(abs(p-q))) for p,q in zip(model.parameters(),initial))
                    dp=float((after.sigmoid()-before.sigmoid()).abs().max())
                assert change>0 and dp>0
                write(out/"pilot.json",dict(parameter_max=change,probability_max=dp,device=str(device),**gpu_report()))
        tune_score=score(model,tune,device,split["tune"])
        current=tune_score["all"]["logloss"][1]
        append(out/"epochs.jsonl",dict(epoch=epoch,loss=float(torch.stack(totals).mean()),tune=tune_score))
        if current<best_loss:
            best_loss=current
            best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    held=score(model,arrays(source/"held.npz"),device,split["held"],out/"held.npz")
    model.cpu()
    pack(out/"independent.pt",net,"independent"); pack(out/"joint.pt",net,"joint")
    result=dict(best_epoch=best_epoch,tune=best_loss,held=held,**gpu_report(),
                weights={p.name:sha(p) for p in out.glob("*.pt")})
    write(out/"result.json",result);print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
