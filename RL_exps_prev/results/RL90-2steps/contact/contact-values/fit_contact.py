"""Matched public-state learning and geometry-level internal model selection."""
from collections import Counter
import json
import os
import sys
import time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch.nn import functional as F
import contact_policy as pol
from contact_banks import HERE,OLD,FOLDS,sha,put
from contact_data import DATA
KIND=["F","R","SUCCESS","EMPTY","BROKEN","LIMIT"]
STEPS=2300

def targets(r):
    c=KIND.index(r["kind"]);reached=c<3;actual=c<2;viable=int(r["viable"])
    factor=2 if c==0 else 1
    stock=r["nonrenewed"]*factor if actual else 0
    slack=r["surplus"]*factor if actual else (64 if c==2 else -50)
    surplus=np.clip(slack/18,-1.5,2.5)
    dur=np.log1p(r["length"])/2;delay=np.log1p(r["length"]-r["oracle_same_site"])/2 if actual else 0
    thresholds=[int(slack>=n and viable) for n in (2,4,8)]
    u=1.26*viable+.34*reached+.20*thresholds[1]+.13*thresholds[2]+.16*np.tanh(surplus)+.25*(c==2)-.14*dur
    end=int(r["full_outcome"]=="SUCCESS") if "full_outcome" in r else -1
    return [c,r["site"],dur,np.clip(stock/35,0,3),surplus,delay,viable,*thresholds,end,reached,u,0]

def extract(split,stop=None):
    files=sorted(DATA.glob(split+"-*.json"))
    if stop is not None:files=files[:stop]
    xs=[];masks=[];gs=[];ys=[];owns=[];names=[];cases=[];times=[]
    for file in files:
        meta=json.loads(file.read_bytes());raw=file.with_suffix(".npz");assert sha(raw)==meta["feature_sha256"]
        with np.load(raw) as d:
            xs.append(d["x"]);masks.append(d["mask"]);gs.append(d["gradient"]);count=len(d["mask"])
        count0=0
        for m in meta["maps"]:
            cases.append(m["geometry"])
            for s in m["states"]:
                own=s["selected"];y=np.zeros((8,14),np.float32);y[:,1]=-1;y[:,10]=-1
                for a,run in s["actions"].items():y[int(a)]=targets(run)
                y[:,13]=np.clip(y[:,12]-y[own,12],-2.5,2.5)
                ys.append(y);owns.append(own);names.append(m["geometry"]);times.append(s["step"]);count0+=1
        assert count==count0
    if stop is None:assert len(cases)==FOLDS[split][1]-FOLDS[split][0] and len(set(cases))==len(cases)
    return dict(x=np.concatenate(xs),m=np.concatenate(masks),g=np.concatenate(gs),y=np.array(ys),
                own=np.array(owns),names=np.array(names),case_ids=cases,times=np.asarray(times))

def join(a,b):
    assert not set(a["case_ids"])&set(b["case_ids"])
    return {k:(a[k]+b[k] if k=="case_ids" else np.concatenate([a[k],b[k]])) for k in a}

def to_tensors(d,ix,dev):
    return tuple(torch.as_tensor(d[k][ix],device=dev,dtype=ty) for k,ty in (
        ("x",torch.float32),("m",torch.bool),("g",torch.long),("y",torch.float32),("own",torch.long)))

def loss(net,batch,joint):
    x,m,g,y,own=batch;o=net(x,m)
    gradient=F.cross_entropy(o[:,:,20:26].reshape(-1,8,2,3)[m].reshape(-1,3),g[m].reshape(-1))
    if not joint:return gradient
    type_loss=F.cross_entropy(o[m][:,:6],y[m][:,0].long())
    hit=m&(y[:,:,1]>=0);terminal=m&(y[:,:,10]>=0)
    site_loss=F.cross_entropy(o[hit][:,6:10],y[hit][:,1].long()) if hit.any() else o.sum()*0
    time_loss=F.smooth_l1_loss(o[m][:,10],y[m][:,2],beta=.2)
    residual=F.smooth_l1_loss(o[hit][:,11:14],y[hit][:,3:6],beta=.2) if hit.any() else o.sum()*0
    viability=F.binary_cross_entropy_with_logits(o[m][:,14:18],y[m][:,6:10])
    sparse=F.binary_cross_entropy_with_logits(o[terminal][:,18],y[terminal][:,10]) if terminal.any() else o.sum()*0
    contact=F.binary_cross_entropy_with_logits(o[m][:,19],y[m][:,11])
    absolute=F.smooth_l1_loss(o[m][:,26],y[m][:,12],beta=.2)
    relative=F.smooth_l1_loss(o[m][:,27],y[m][:,13],beta=.08)
    # Prioritize sibling orderings with a true margin, while keeping all equal siblings in regression.
    truth=y[:,:,12,None]-y[:,None,:,12]
    diff=o[:,:,26,None]-o[:,None,:,26]
    compare=m[:,:,None]&m[:,None,:]&(truth.abs()>.055)
    rank=F.softplus(-4*truth[compare].sign()*diff[compare]).mean() if compare.any() else o.sum()*0
    # Relative time and contact viability are identifiable even when absolute map difficulty is hidden.
    predtime=o[:,:,10,None]-o[:,None,:,10];truetime=y[:,:,2,None]-y[:,None,:,2]
    same=m[:,:,None]&m[:,None,:]&(y[:,:,0,None]==y[:,None,:,0])
    delta_time=F.smooth_l1_loss(predtime[same],truetime[same],beta=.1)
    return (.27*gradient+.67*type_loss+.33*site_loss+.58*time_loss+.44*residual+.85*viability+.24*sparse+
            .15*contact+.68*absolute+.57*relative+.32*rank+.42*delta_time)

def sampling(d):
    m=d["m"];y=d["y"]
    span=lambda j:np.where(m,y[:,:,j],-1e6).max(1)-np.where(m,y[:,:,j],1e6).min(1)
    w=np.ones(len(y))+.85*(span(0)>0)+1.65*(span(6)>0)+.65*(span(2)>.25)+.8*(span(12)>.35)
    # Avoid giving long prefixes disproportionate influence on a random choice of map.
    counts=Counter(d["names"]);w/=np.sqrt([counts[k] for k in d["names"]])
    return w/w.sum()

def train(family,seed,fit,val,stats,probs):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);device="cuda" if torch.cuda.is_available() else "cpu"
    net=pol.ContactNet(fit["x"].shape[-1]);net.mu.copy_(torch.from_numpy(stats[0]));net.sd.copy_(torch.from_numpy(stats[1]));net.to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.0015);best=1e6;log=[];start=time.monotonic()
    path=HERE/(family+"-"+str(seed)+".pt");joint=family=="contact"
    for i in range(1,STEPS+1):
        net.train();ids=rng.choice(len(probs),128,p=probs)
        l=loss(net,to_tensors(fit,ids,device),joint);opt.zero_grad(set_to_none=True);l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if i==1300:opt.param_groups[0]["lr"]=.00032
        if i in (1,220,600,1000,1300,1700,2000,STEPS):
            net.eval();vals=[]
            with torch.inference_mode():
                for j in range(0,len(val["x"]),128):vals.append(float(loss(net,to_tensors(val,slice(j,j+128),device),joint)))
            v=float(np.mean(vals));log.append([i,float(l.detach()),v])
            if v<best:
                best=v;torch.save(dict(state={k:q.cpu() for k,q in net.state_dict().items()},width=net.width,step=i),path)
            print(family,seed,i,round(v,4),round(time.monotonic()-start,1),flush=True)
    return dict(family=family,seed=seed,sha256=sha(path),filename=path.name,selected_step=torch.load(path,weights_only=True)["step"],history=log)

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    old=extract("archived");fresh=extract("fit");val=extract("validation");fit=join(old,fresh)
    assert not set(fit["case_ids"])&set(val["case_ids"])
    xx=fit["x"][fit["m"]].astype(np.float32);stats=(xx.mean(0),xx.std(0).clip(.04));p=sampling(fit);del xx
    parts={}
    for fam,seed in (("contact",417071),("contact",417073),("gradient",417071)):
        receipt=HERE/f"{fam}-{seed}-fit.json"
        if not receipt.is_file():put(receipt,train(fam,seed,fit,val,stats,p))
        parts[f"{fam}-{seed}"]=json.loads(receipt.read_bytes())
    def count(d):return dict(maps=len(d["case_ids"]),forks=len(d["m"]),actions=int(d["m"].sum()))
    put(HERE/"fit-report.json",dict(archived=count(old),additional=count(fresh),validation=count(val),width=int(fit["x"].shape[2]),
           families=parts,old_archive_sha256={n:sha(OLD/n) for n in ("initial-branch-trips.zip","early-physical-trips.zip")},geometry_match=0))
if __name__=="__main__":main()
