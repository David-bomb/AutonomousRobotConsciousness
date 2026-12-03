"""Reconstruct the E89 balanced sampling, first update, frozen routing-head selection and held evaluation."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
from check_geometry import HERE,BR
from roads89 import Costs
RUN=BR/"runs"
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]
def records(role,arm):
    items=[]
    for folder in [RUN/"LR01p",*sorted(RUN.glob("LR01t-*"))]:
        for r in rows(folder/"index.jsonl"):
            if r["role"]==role:
                items.append((r["i"],folder,r))
    output=[]
    for _,folder,r in sorted(items):
        p=folder/r["data"]; assert sha(p)==r["sha"]
        with np.load(p) as data:
            if not all((data[a+"_price"]>=0).any() for a in ("L","W")):continue
            x,price,slot=[data[arm+"_"+k] for k in ("x","price","slot")]
        usable=np.any(price>=0,axis=1)
        frame=[np.flatnonzero((slot==s)&usable) for s in range(4)]
        output.append((r["name"],r["family"],x,price,[fr for fr in frame if len(fr)]))
    return output
def model(path=None):
    torch.manual_seed(89003)
    net=Costs()
    if path:
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval()
def avg(values,frames):
    return np.mean([values[fr].mean(0) for fr in frames],axis=0)
def pilot(arm):
    data=records("fit",arm)
    got=read(RUN/f"LR02p-{arm}/result.json")
    assert [[name,fam] for name,fam,*_ in data]==read(RUN/f"LR02p-{arm}/panel.json")["maps"]
    values=np.random.default_rng(89004).random((4,128))
    xs,ys=[],[]
    for column in values.T:
        a,b,c,d=column
        _,_,x,prices,groups=data[int(a*len(data))]
        frame=groups[int(b*len(groups))]
        site=frame[int(c*len(frame))]
        moves=np.flatnonzero(prices[site]>=0)
        move=moves[int(d*len(moves))]
        xs.append(x[site,move]);ys.append(prices[site,move])
    xx=torch.from_numpy(np.stack(xs));y=torch.tensor(ys,dtype=torch.float32)
    net=model();opt=torch.optim.Adam(net.parameters(),lr=.001)
    pred=net(xx);loss=(pred-y).square().mean();loss.backward()
    grad=float(torch.sqrt(sum(p.grad.square().sum() for p in net.parameters())))
    opt.step()
    with torch.no_grad():delta=float((net(xx)-pred).abs().max())
    logged=rows(RUN/f"LR02p-{arm}/updates.jsonl")[0]
    assert np.isclose(float(loss.detach()),logged["loss"],atol=2e-6) and abs(grad-got["grad"])<3e-5 and abs(delta-got["cost"])<3e-5
    return dict(maps=len(data),loss=float(loss.detach()),gradient=grad,first_cost_shift=delta)
@torch.no_grad()
def tune(arm):
    folder=RUN/f"LR02t-{arm}"
    reports=rows(folder/"tune.jsonl");stat=rows(folder/"updates.jsonl")
    assert [r["update"] for r in stat]==list(range(1,2001)) and all(np.isfinite(r["loss"]+r["grad"]) for r in stat)
    result={k:[] for k in ("W","L")}
    for d in result:
        data=records("tune",d)
        for t in (500,1000,2000):
            p=folder/f"route-{t:04d}.pt";net=model(p)
            error=[]
            for _,_,x,prices,frames in data:
                m=prices>=0;prediction=net(torch.from_numpy(x)).numpy()
                err=np.where(m,(prices-prediction)**2,0).sum(axis=1)/np.maximum(m.sum(1),1)
                error.append(avg(err,frames))
            result[d].append(float(np.mean(error)))
    means=np.mean([result["W"],result["L"]],axis=0)
    assert np.allclose(means,[r["mse"] for r in reports],atol=3e-6)
    for i,r in enumerate(reports):
        assert np.allclose(r["by_arm"],[result["W"][i],result["L"][i]],atol=3e-6)
        assert r["sha"]==sha(folder/f"route-{r['update']:04d}.pt")
    win=reports[int(np.argmin(means))]
    assert win["sha"]==read(folder/"selection.json")["sha"]==sha(folder/"selected.pt")
    return dict(steps=2000,tune_means=means.tolist(),chosen=win["update"],weights_sha=win["sha"])
@torch.no_grad()
def held():
    root=RUN/"LR03";official=read(root/"result.json")
    actual={(r["panel"],r["name"]):r["values"] for r in rows(root/"maps.jsonl")}
    nets={arm:model(RUN/f"LR02t-{arm}/selected.pt") for arm in ("W","L")}
    outcome={}
    for arm in ("W","L"):
        data=records("held",arm);measured=[];groups=defaultdict(list)
        for j,(name,family,x,prices,frames) in enumerate(data):
            pub=x[:,:,44].argmax(1);m=x[:,:,47]>0
            ids=np.arange(len(pub));right=prices[ids,pub]==0
            predictions=[pub]
            for k,net in nets.items():
                scores=np.where(m,net(torch.from_numpy(x)).numpy(),np.inf)
                a=scores.argmin(1)
                predictions.append(np.where(scores[ids,pub]-scores[ids,a]>.6,a,pub))
            per=[]
            for p in predictions:
                good=prices[ids,p]==0
                per.append(avg(np.stack([good,good&~right,~good&right,p!=pub,right],axis=1),frames))
            assert np.allclose(per,actual[arm,name],atol=1e-8),(arm,name)
            measured.append(per);groups[family].append(j)
        arr=np.array(measured);delta=arr[:,2,0]-arr[:,1,0]
        rng=np.random.default_rng(89005)
        resampled=np.concatenate([rng.choice(v,size=(2000,len(v))) for v in groups.values()],1)
        ci=np.quantile(delta[resampled].mean(1),[.025,.975])
        assert np.allclose(ci,official[arm]["CI95"]) and np.allclose(arr.mean(0),official[arm]["means"])
        outcome[arm]=dict(maps=len(data),accuracies=arr.mean(0)[:,0].tolist(),L_minus_W=float(delta.mean()),stratified_pair_CI=ci.tolist())
    return outcome
if __name__=="__main__":
    torch.set_num_threads(1)
    stage=sys.argv[1]
    result=held() if stage=="LR03" else {arm:(pilot if stage=="LR02p" else tune)(arm) for arm in ("W","L")}
    with (HERE/(stage+"-audit.json")).open("x",encoding="utf-8") as file:json.dump(result,file,indent=2)
    print(json.dumps(result))
