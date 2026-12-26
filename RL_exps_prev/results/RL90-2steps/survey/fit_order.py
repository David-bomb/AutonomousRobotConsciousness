"""Exact resource-order targets on train with progressively greater allowance for exploratory detours."""
from collections import deque
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from order_model import HERE,metric,featurize,Net
from policy import ROOT,MOVES
from maze.levels import Level
from maze.environment import Environment,Status

EXTRA=(0,2,4,7,12,18)
def required(full,extra):
    sites=full[:4,:4]+extra;needs=np.full(4,10000,dtype=int)
    for i in range(4):
        endpoint=full[i,4]+extra
        if endpoint<=(100 if i<2 else 199):needs[i]=endpoint
        for j in range(4):
            if (i<2)!=(j<2) and sites[i,j]<=50:needs[i]=min(needs[i],sites[i,j]+1)
    for _ in range(10):
        fresh=needs.copy()
        for i in range(4):
            own=100 if i<2 else 199
            for j in range(4):
                if i==j:continue
                leg=sites[i,j];same=(i<2)==(j<2)
                if leg>own or (not same and own-leg<needs[j]):continue
                fresh[i]=min(fresh[i],leg+(needs[j] if same else 1))
        if np.array_equal(fresh,needs):break
        needs=fresh
    return needs

def labels(ds,needs,fuel,hp):
    stock=np.array([fuel,2*hp-1]);out=np.zeros((3,len(EXTRA)),dtype=np.uint8)
    nearest=[np.flatnonzero(ds[2*k:2*k+2]==ds[2*k:2*k+2].min())+2*k for k in range(2)]
    for j,extra in enumerate(EXTRA):
        for k in range(2):
            for site in nearest[k]:
                walk=ds[site]+extra
                if ds[site]>0 and walk<=stock[k] and stock[1-k]-walk>=max(1,needs[j][site]):
                    out[k,j]=1
        out[2,j]=ds[4]+extra<=min(stock)
    return out

def collect():
    rng=np.random.default_rng(880315)
    source=ROOT/"results/E-0016/sequence/train.jsonl"
    rows={r["name"]:r for r in map(json.loads,source.read_bytes().splitlines())}
    folder=HERE/"order-data";folder.mkdir(exist_ok=True)
    for group in ("samples1","samples2"):
        inpath=HERE.parent/"sensor"/group
        for i,file in enumerate(sorted(inpath.glob("*.npz"))):
            if file.stem not in rows:continue
            target=folder/(group+"_"+file.name)
            if target.exists():continue
            row=rows[file.stem];level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
            env=Environment(level,health_period=2);w=len(level.grid[0]);g=level.goal[1]*w+level.goal[0]
            full=metric(level.grid,g,g)[:,:,0];needs=[required(full[:,:5],e) for e in EXTRA]
            with np.load(file) as src:actions=src["actions"]
            xs=[];ys=[];pair=(None,None)
            for k,a in enumerate([*actions,-1]):
                if env.status!=Status.RUNNING:break
                v=env.view
                if k%2==0 or min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)<=5:
                    ds=metric(level.grid,v.position[1]*w+v.position[0],g)[:,5,0]
                    for f,h in [(v.fuel,v.health),(max(1,min(100,v.fuel+int(rng.integers(-8,12)))),
                                                  max(1,min(100,v.health+int(rng.integers(-5,8)))))]:
                        xs.append(featurize(v,pair,(f,h)));ys.append(labels(ds,needs,f,h))
                if a<0:break
                pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[a])
            np.savez_compressed(target,x=np.asarray(xs,dtype="f2"),y=ys)
            if (i+1)%100==0:print(group,i+1,flush=True)

def fit():
    torch.manual_seed(123625);torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    xs={False:[],True:[]};ys={False:[],True:[]}
    for f in sorted((HERE/"order-data").glob("*.npz")):
        key=f.stem.split("_",1)[1]
        val=int(sha256(key.encode()).hexdigest()[:8],16)%10==0
        with np.load(f) as a:
            if len(a["x"]):xs[val].append(a["x"]);ys[val].append(a["y"])
    x,xv=[torch.from_numpy(np.concatenate(xs[k])).to(device).float() for k in (False,True)]
    y,yv=[torch.from_numpy(np.concatenate(ys[k])).to(device).float() for k in (False,True)]
    net=Net(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.006)
    hard=torch.where((y[:,0,1]!=y[:,1,1])|(y[:,0,3]!=y[:,1,3]))[0]
    best=1.e9;log=[]
    for i in range(1,2401):
        idx=torch.cat([torch.randint(len(y),(160,),device=device),hard[torch.randint(len(hard),(80,),device=device)]])
        z=net(x[idx]);loss=F.binary_cross_entropy_with_logits(z,y[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%200==0:
            with torch.inference_mode():error=float(F.binary_cross_entropy_with_logits(net(xv),yv))
            if error<best:
                best=error;torch.save(dict(n=x.shape[1],state={k:a.cpu() for k,a in net.state_dict().items()}),HERE/"order.pt")
            log.append([i,error])
    result=dict(train=len(x),valid=len(xv),seed=123625,allowances=EXTRA,validation_loss=log,
                weights_sha256=sha256((HERE/"order.pt").read_bytes()).hexdigest())
    (HERE/"order-fit.json").write_text(json.dumps(result,indent=2),encoding="utf8");print(result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"]);args=p.parse_args();globals()[args.action]()
