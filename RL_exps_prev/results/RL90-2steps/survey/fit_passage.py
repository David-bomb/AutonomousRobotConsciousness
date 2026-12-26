"""Train on verified first unknown steps of shortest service paths in physical training mazes."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from atlas_data import DEST
from global_atlas import DX,DY,HERE,SIDE
from passage_policy import candidates,model

OUT=HERE/"passage-training"


def collect(begin,end):
    OUT.mkdir(exist_ok=True)
    for i in range(begin,end):
        path=OUT/f"{i:05}.npz"
        if path.exists():continue
        with np.load(DEST/path.name) as src:
            image,state,label,actual,dist=[src[k] for k in ("image","state","labels","actual","distances")]
        rows=[];labels=[];checked=0
        for img,s,base in zip(image,state,label):
            m,x=candidates(img,s)
            if not len(m):continue
            k,u,v,depth,mask,complete=m.T
            # A diagonal also needs both intermediate cardinal cells to be physically open.
            ok=(actual.ravel()[v]!=1)&(actual[u//SIDE,v%SIDE]!=1)&(actual[v//SIDE,u%SIDE]!=1)
            truth=ok & (dist.reshape(3,-1)[k,v].astype(int)+depth==s[4+k])
            for service in range(2):
                if not s[4+service]:continue
                wanted=sum(1<<a for a in range(8) if base[a,service]==1)
                found=np.bitwise_or.reduce(mask[truth & (k==service)],initial=0)
                if wanted!=found:raise ValueError(("missing true direction",i,s.tolist(),service,wanted,int(found)))
                checked+=1
            rows.append(x.astype(np.float16));labels.append(truth)
        tmp=path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,x=np.concatenate(rows) if rows else np.empty((0,46),np.float16),
                            y=np.concatenate(labels) if rows else np.empty(0,bool),gauges=checked)
        tmp.replace(path)
        if (i+1-begin)%500==0:print(i+1,flush=True)


def fit(count,steps):
    bags=[([],[]) for _ in range(2)]
    checks=0
    for i in range(count):
        bag=bags[int(i%13==0)]
        with np.load(OUT/f"{i:05}.npz") as z:
            bag[0].append(z["x"]);bag[1].append(z["y"]);checks+=int(z["gauges"])
    (x,y),(vx,vy)=[tuple(np.concatenate(values) for values in bag) for bag in bags]
    torch.set_num_threads(1);torch.manual_seed(29112971);rng=np.random.default_rng(29112971)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=model().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.005)
    valid=rng.choice(len(vy),min(40000,len(vy)),replace=False)
    hot=np.flatnonzero(y);history=[];best=float("inf")
    for it in range(1,steps+1):
        ids=np.r_[rng.integers(len(y),size=768),rng.choice(hot,128)]
        inp=torch.as_tensor(x[ids],device=device,dtype=torch.float32)
        target=torch.as_tensor(y[ids],device=device,dtype=torch.float32)
        logits=net(inp).ravel()
        loss=F.binary_cross_entropy_with_logits(logits,target)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it in (steps//2,steps*4//5):
            for group in opt.param_groups:group["lr"]*=.4
        if it%300==0 or it==steps:
            with torch.inference_mode():
                pred=np.concatenate([net(torch.as_tensor(vx[b],device=device,dtype=torch.float32)).sigmoid().cpu().numpy().ravel()
                                     for b in np.array_split(valid,20)])
            mse=float(np.mean((pred-vy[valid])**2));history.append([it,mse]);print(history[-1],flush=True)
            if mse<best:
                best=mse;torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},HERE/"passage.pt")
    (HERE/"passage-fit.json").write_text(json.dumps(dict(maps=count,train=len(y),validation=len(vy),
        positive_train=int(y.sum()),positive_validation=int(vy.sum()),checked_gauges=checks,history=history),indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("operation",choices=("collect","fit"))
    ap.add_argument("left",type=int);ap.add_argument("right",type=int)
    a=ap.parse_args()
    if a.operation=="collect":collect(a.left,a.right)
    else:fit(a.left,a.right)
