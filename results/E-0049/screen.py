"""Replay-free research screen. The only model features are static BlindView landmarks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R=ROOT/"results"
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]
from maze.environment import Environment
from maze.levels import Level
from policy import BlindView

PIN_TRAIN="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
PIN_DEV="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
FILES={
    "G05":"E-0021/conditional/runs/G05-u12-dev.jsonl",
    "L02":"E-0024/runs/L02/rl-04.jsonl",
    "Q05":"E-0027/runs/Q05/u6/dev.jsonl",
    "P04D":"E-0035/runs/P04D/dev.jsonl",
    "I02":"E-0020/itinerary/runs/I02/rl-08.jsonl",
    "RGV01":"E-0028/evaluation/RGV01/outcomes.jsonl",
    "W04":"E-0038/evaluation/W04/outcomes.jsonl",
    "PH06":"E-0040/evaluation/PH06/outcomes.jsonl",
    "Y06":"E-0041/evaluation/Y06/dev.jsonl",
    "U06":"E-0043/evaluation/U06/outcomes.jsonl",
    "Z05":"E-0045/evaluation/Z05/dev.jsonl",
    "Q02u":"E-0046/runs/Q02u/initial.jsonl",
    "Q02c":"E-0046/runs/Q02c/initial.jsonl"}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def write(path,r):
    path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")


def registry():
    return {k:dict(file=p,sha=sha(R/p)) for k,p in FILES.items()}


def maximum(out):
    fixed=json.loads((HERE/"runs/G-LOCK/registry.json").read_text(encoding="utf-8"))
    if registry()!=fixed:raise ValueError("recorded portfolio inputs changed")
    bank=R/"E-0018/data/dev.jsonl"
    if sha(bank)!=PIN_DEV:raise ValueError("unapproved dev")
    base=lines(bank);names=[r["name"] for r in base];family=[r["family"] for r in base]
    included={};sources={}
    for label,filename in FILES.items():
        path=R/filename;rows=lines(path);by={r["name"]:r for r in rows}
        if len(rows)!=100 or set(by)!=set(names):raise ValueError(path)
        for n,f in zip(names,family):
            r=by[n]
            if r.get("family",f)!=f or len(r["moves"])!=r["steps"]:raise ValueError((path,n))
        included[label]=np.array([by[n]["status"]=="SUCCESS" for n in names],bool)
        sources[label]=dict(path=filename,sha=sha(path))
    result={}
    for group,keys in (("four",list(FILES)[:4]),("extended",list(FILES))):
        hits=np.stack([included[k] for k in keys])
        report={}
        for f in sorted(set(family)):
            matched=np.array(family)==f
            scores=hits[:,matched].sum(1)
            report[f]=dict(best_constant=int(scores.max()),any=int(hits[:,matched].any(0).sum()),
                           best=[k for k,s in zip(keys,scores) if s==scores.max()])
        result[group]=dict(per_policy={k:int(a.sum()) for k,a in zip(keys,hits)},oracle_map=int(hits.any(0).sum()),
                oracle_family=sum(r["best_constant"] for r in report.values()),families=report,
                unresolved=[k for k,b in zip(names,~hits.any(0)) if b],
                per_map={n:[k for k in keys if included[k][j]] for j,n in enumerate(names)})
    write(out/"result.json",result);write(out/"manifest.json",dict(code=sha(HERE/"screen.py"),dev=PIN_DEV,files=sources))


def static_features(v):
    if type(v) is not BlindView:raise TypeError("expected BlindView")
    h=len(v.memory);w=len(v.memory[0]);px,py=v.position
    goal=np.array([px+v.dx,py+v.dy])
    cells=np.frombuffer("".join(v.memory).encode("ascii"),np.uint8).reshape(h,w)
    sets=[np.argwhere(cells==ord(k))[:,::-1] for k in "FR"]
    diag=max(w,h);feat=[np.log1p(diag)/5,min(w,h)/diag]
    for pts in sets+[np.concatenate(sets)]:
        feat.extend([not len(pts),np.log1p(len(pts))/4])
        if len(pts):
            delta=np.abs(pts-goal)/diag
            radial=delta.max(1);manhattan=delta.sum(1)
            pair=np.max(np.abs(pts[:,None]-pts[None,:]),2)/diag
            geometric=np.sort(np.abs(pts.mean(0)-goal)/diag)
            eig=np.linalg.eigvalsh((pts-pts.mean(0)).T@(pts-pts.mean(0))/len(pts))/diag**2
            border=np.minimum(pts,np.array([w-1,h-1])-pts).min(1)/diag
            feat.extend([*np.quantile(radial,[0,.25,.5,.75,1]),radial.mean(),manhattan.mean(),
                         *np.quantile(pair,[.5,.9,1]),*geometric,*eig,border.mean(),
                         *(np.bincount((pts[:,0]%2)*2+(pts[:,1]%2),minlength=4)/len(pts)).tolist()])
        else:feat.extend([0.]*19)
    if all(len(p) for p in sets):
        distances=np.max(np.abs(sets[0][:,None]-sets[1][None,:]),2)/diag
        feat.extend([distances.min(),distances.mean(),distances.max(),distances.min(0).mean(),distances.min(1).mean()])
    else:feat.extend([0.]*5)
    return np.array(feat,np.float32)


class Selector(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,4))
    def forward(self,x):return self.net(x)


def screen(out):
    train=R/"E-0020/train-t01/train.jsonl";source=R/"E-0042/runs/S01/singles.jsonl"
    if sha(train)!=PIN_TRAIN:raise ValueError("unapproved train")
    if sha(source)!="e079c9dd2ccf670aa8a65499db43d480b8637314e0ba96fd86883c136493bee0":
        raise ValueError("changed outcome matrix")
    if sha(R/"E-0042/runs/S01/split.json")!="5edd6754c81b4740def92775430ea7e512c1844d47c3ddb234886d36bebefe64":
        raise ValueError("changed partition")
    maps={r["name"]:r for r in lines(train)}
    original=lines(source);x=[];y=[];roles=[]
    for r in original:
        row=maps[r["name"]]
        level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
        v=BlindView.observe(Environment(level).view);vec=static_features(v)
        gx=v.position[0]+v.dx;gy=v.position[1]+v.dy
        alternative=tuple("".join(ch if ch in "FR" else "#" for ch in line) for line in v.memory)
        synthetic=BlindView(alternative,("###","###","###"),(0,0),gx,gy,17,None,None,None)
        if not np.array_equal(vec,static_features(synthetic)):raise ValueError("nonstatic features")
        x.append(vec)
        if [z["schedule"] for z in r["routes"]]!=[[[0,i]] for i in range(4)]:raise ValueError(row["name"])
        y.append([z["success"] for z in r["routes"]]);roles.append(r["subset"])
    x=np.stack(x);y=np.asarray(y,np.float32);roles=np.asarray(roles)
    train_ids=np.flatnonzero(roles=="fit");held=np.flatnonzero(roles=="held")
    if (len(train_ids),len(held))!=(300,100) or len({r["name"] for r in original})!=400:raise ValueError("wrong split")
    write(out/"inputs.json",dict(train=PIN_TRAIN,source=sha(source),code=sha(HERE/"screen.py"),seed=49001,
             fit=[original[i]["name"] for i in train_ids],held=[original[i]["name"] for i in held]))
    torch.manual_seed(49001);rng=np.random.default_rng(49001);net=Selector(x.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    train_x=torch.tensor(x[train_ids],device="cuda");train_y=torch.tensor(y[train_ids],device="cuda")
    for u in range(1,301):
        idx=rng.integers(len(train_ids),size=64)
        logits=net(train_x[idx]);loss=nn.functional.binary_cross_entropy_with_logits(logits,train_y[idx])
        if u==1:previous=[p.detach().clone() for p in net.parameters()]
        opt.zero_grad();loss.backward();opt.step()
        if u==1:
            with torch.no_grad():
                dw=max(float((p-q).abs().max()) for p,q in zip(net.parameters(),previous))
                dp=float((net(train_x[idx]).sigmoid()-logits.detach().sigmoid()).abs().max())
            write(out/"pilot.json",dict(dw=dw,dp=dp,loss=float(loss.detach()),gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_reserved()))
            if not min(dw,dp)>0:raise ValueError("supervised pilot failed")
    torch.save(net.state_dict(),out/"frozen.pt")
    write(out/"freeze.json",dict(weights=sha(out/"frozen.pt"),steps=300))
    with torch.no_grad():pred=net(torch.tensor(x[held],device="cuda")).sigmoid().cpu().numpy()
    baseline=int(y[train_ids].sum(0).argmax());choice=pred.argmax(1)
    chosen=y[held,choice];fixed=y[held,baseline]
    write(out/"result.json",dict(fit_scores=y[train_ids].sum(0).tolist(),held_scores=y[held].sum(0).tolist(),
            fixed=baseline,held_fixed=int(fixed.sum()),chosen=int(chosen.sum()),oracle=int(y[held].max(1).sum()),
            uniform_expected=float(y[held].mean(1).sum()),gains=int(((chosen==1)&(fixed==0)).sum()),
            losses=int(((chosen==0)&(fixed==1)).sum()),choices=np.bincount(choice,minlength=4).tolist(),
            rows=[dict(name=original[i]["name"],outcomes=y[i].tolist(),pred=p.tolist(),choice=int(c))
                  for i,p,c in zip(held,pred,choice)]))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("G-LOCK","G-MAX","G-SCREEN"))
    stage=parser.parse_args().stage;out=HERE/"runs"/stage;out.mkdir(parents=True,exist_ok=False)
    if stage=="G-LOCK":write(out/"registry.json",registry())
    elif stage=="G-MAX":maximum(out)
    else:screen(out)
