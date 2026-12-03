"""Paired initialization, geometry splits, action rows, batches and optimizer for both horizons."""
from collections import Counter
import json
import os
import sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch.nn import functional as TF
from seq_banks import HERE,RANGES,EXTRA,put,sha
from seq_policy import SequenceNet
KINDS=("F","R","SUCCESS","EMPTY","BROKEN","LIMIT")
SEEDS=(736801,736802);STEPS=1800

def target(record):
    kind=record["kind"] if record["status"]=="RUNNING" else record["status"]
    c=KINDS.index(kind);t=np.log1p(record["length"])/3
    stock=(2*record["health"] if c==0 else record["fuel"] if c==1 else min(record["fuel"],2*record["health"]))
    reached=c<3;robust=[int(reached and (c==2 or stock>=r)) for r in (3,8,15)]
    u=1.4*reached+.38*(c==2)+.14*np.tanh(stock/15)*reached+.14*robust[1]+.11*robust[2]-.16*t*reached
    return [c,t,stock/45,int(reached),*robust,u,0]

def dataset(stage,quick=False):
    xs=[];ms=[];qs=[];gs=[];y=[];own=[];stock=[];weights=[];names=[];ph=[];offset=[];shards={}
    for typ in (("archive","fresh","extended") if stage=="fit" else ("archive","fresh")):
        s=typ+"-"+stage;files=sorted((HERE/"branches").glob(s+"-*.json"))
        if quick:files=files[:1]
        elif len(files)*10!=(RANGES|EXTRA)[s][1]-(RANGES|EXTRA)[s][0]:raise ValueError((s,len(files)))
        for f in files:
            meta=json.loads(f.read_bytes());npz=f.with_suffix(".npz");assert meta["tensors"]==sha(npz);shards[f.name]=sha(f)
            with np.load(npz) as d:
                xs.append(d["x"]);ms.append(d["m"]);qs.append(d["q"])
            for row in meta["maps"]:
                gs.append(row["geometry"])
                for st in row["states"]:
                    labels=np.zeros((8,2,9),np.float32);labels[:,:,0]=-1
                    for a,run in st["actions"].items():
                        a=int(a);labels[a,1]=target(run["long"])
                        if st["prior"] is None:labels[a,0]=target(run["next_event"])
                    entry=st["base"]
                    for h in (0,1):labels[:,h,8]=np.clip(labels[:,h,7]-labels[entry,h,7],-2.8,2.8)
                    y.append(labels);own.append(entry);stock.append(st["W9"]);names.append(row["geometry"])
                    ph.append(0 if st["prior"] is None else 1 if st["prior"]=="F" else 2);offset.append(st["step"])
    assert len(gs)==len(set(gs))
    m=np.concatenate(ms);y=np.array(y);names=np.array(names);phase=np.array(ph)
    # Scene sampling balances observation phases and geometry; no long endpoint enters this sampler.
    by=Counter(names);freq=Counter(phase)
    p=np.array([1/np.sqrt(by[n]*freq[k]) for n,k in zip(names,phase)]);p/=p.sum()
    return dict(x=np.concatenate(xs),m=m,q=np.concatenate(qs),y=y,base=np.array(own),w9=np.array(stock),phase=phase,
                times=np.array(offset),names=names,geometry=set(gs),p=p,shards=shards)

def tensors(d,ids,dev):
    return [torch.as_tensor(d[k][ids],dtype=t,device=dev) for k,t in (("x",torch.float32),("m",torch.bool),
          ("y",torch.float32),("base",torch.long),("w9",torch.long))]

def loss(net,b,which):
    x,m,y,base,w9=b;out=net(x,m);h=int(which=="long");t=y[:,:,h];valid=m&(t[:,:,0]>=0)
    aux=m&(y[:,:,0,0]>=0);ce=TF.cross_entropy(out[:,:,22].masked_fill(~m,-1e4),base)
    if not valid.any():return .12*ce
    scores=out[valid];truth=t[valid];kind=TF.cross_entropy(scores[:,:6],truth[:,0].long())
    time=TF.smooth_l1_loss(scores[:,6],truth[:,1],beta=.15);reserve=TF.smooth_l1_loss(scores[:,7],truth[:,2],beta=.25)
    reach=TF.binary_cross_entropy_with_logits(scores[:,8:12],truth[:,3:7])
    utility=TF.smooth_l1_loss(scores[:,12],truth[:,7],beta=.15)+TF.smooth_l1_loss(scores[:,13],truth[:,8],beta=.12)
    diff=t[:,:,7,None]-t[:,None,:,7];pred=out[:,:,12,None]-out[:,None,:,12]
    pairs=valid[:,:,None]&valid[:,None,:]&(diff.abs()>.07)
    rank=TF.softplus(-4*pred[pairs]*diff[pairs].sign()).mean() if pairs.any() else out.sum()*0
    dt=t[:,:,1,None]-t[:,None,:,1];pt=out[:,:,6,None]-out[:,None,:,6]
    same=valid[:,:,None]&valid[:,None,:]&(t[:,:,0,None]==t[:,None,:,0])
    relative=TF.smooth_l1_loss(pt[same],dt[same],beta=.1)
    common=out.sum()*0
    if aux.any():
        a=out[aux];s=y[:,:,0][aux]
        common=.30*TF.cross_entropy(a[:,14:20],s[:,0].long())+.16*TF.smooth_l1_loss(a[:,20:22],s[:,1:3],beta=.18)
    return .71*kind+.64*time+.39*reserve+.78*reach+.75*utility+.34*rank+.30*relative+common+.12*ce

def train(which,seed,fit,val,norm,steps):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);dev="cuda" if torch.cuda.is_available() else "cpu"
    model=SequenceNet(fit["x"].shape[2]);model.mu.copy_(torch.from_numpy(norm[0]));model.sd.copy_(torch.from_numpy(norm[1]));model.to(dev)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00075,weight_decay=.0013);best=1e20;hist=[];file=HERE/f"{which}-{seed}.pt"
    for i in range(1,steps+1):
        ids=rng.choice(len(fit["m"]),128,p=fit["p"]);model.train();optimizer.zero_grad(set_to_none=True)
        z=loss(model,tensors(fit,ids,dev),which);z.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);optimizer.step()
        if i==1000:optimizer.param_groups[0]["lr"]=.00028
        if i in (1,200,450,750,1000,1400,steps):
            model.eval()
            with torch.inference_mode():errors=[float(loss(model,tensors(val,slice(j,j+128),dev),which)) for j in range(0,len(val["m"]),128)]
            err=float(np.mean(errors));hist.append([i,float(z.detach()),err]);print(which,seed,i,round(err,4),flush=True)
            if err<best:
                best=err;torch.save(dict(state={k:v.cpu() for k,v in model.state_dict().items()},width=model.width,step=i),file)
    return dict(horizon=which,seed=seed,history=hist,weights=file.name,sha256=sha(file),step=torch.load(file,weights_only=True)["step"])
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    fit=dataset("fit");val=dataset("val");assert not fit["geometry"]&val["geometry"]
    xx=fit["x"][fit["m"]].astype(np.float32);norm=(xx.mean(0),xx.std(0).clip(.05));del xx
    models={}
    for seed in SEEDS:
        for name in ("short","long"):
            p=HERE/f"{name}-{seed}-fit.json"
            if not p.exists():put(p,train(name,seed,fit,val,norm,STEPS))
            models[p.stem]=json.loads(p.read_bytes())
    desc=lambda d:dict(n=len(d["geometry"]),forks=len(d["m"]),actions=int(d["m"].sum()),
        phases={str(p):dict(forks=int((d["phase"]==p).sum()),actions=int(d["m"][d["phase"]==p].sum())) for p in (0,1,2)},shards=d["shards"])
    put(HERE/"fit.json",dict(fit=desc(fit),validation=desc(val),models=models,steps=STEPS,seeds=SEEDS))
if __name__=="__main__":main()
