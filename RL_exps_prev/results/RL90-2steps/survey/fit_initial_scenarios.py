"""Fit opening predictions to physical terminal returns and full-map first-action labels."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from clone_wave4 import HERE,SOURCE,env_for
from late_opportunities import teacher
from initial_scenarios import features,model,parent,scenarios

OUT=HERE/"initial-scenario-data"


def collect(begin,end):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    raw=SOURCE.read_bytes().splitlines()
    for i in range(begin,end):
        target=OUT/f"{i:05}.npz"
        if target.exists():continue
        row=json.loads(raw[i]);env=env_for(row);v=env.view
        q=parent().adjust(v,(None,None));legal=q>-1.e5
        w=scenarios(v);x=features(v,q,w)
        costs=teacher.Teacher(env.level).scores(env)
        y=np.stack([costs<teacher.INF,costs==costs.min()],1)
        tmp=target.with_suffix(".partial.npz")
        np.savez_compressed(tmp,x=x,worlds=w,y=y,legal=legal,geometry=row["geometry"]);tmp.replace(target)
        if (i+1-begin)%100==0:print(i+1,flush=True)


def fit(count,steps):
    torch.set_num_threads(1);torch.manual_seed(29112984);rng=np.random.default_rng(29112984)
    xs=[];ys=[];ms=[]
    for i in range(count):
        with np.load(OUT/f"{i:05}.npz") as src:
            x=src["x"];aux=src["y"];legal=src["legal"];key=str(src["geometry"])
        returns=np.full(8,-1.,np.float32)
        if i<600:
            r=json.loads((HERE/"initial-branches"/f"{i:05}.json").read_bytes());assert key==r["geometry"]
            for a,trip in r["runs"].items():returns[int(a)]=trip["outcome"]=="SUCCESS"
        xs.append(x);ys.append(np.c_[returns,aux]);ms.append(legal)
    x=torch.tensor(np.stack(xs));y=torch.tensor(np.stack(ys),dtype=torch.float32);legal=torch.tensor(np.stack(ms))
    train=np.flatnonzero(np.arange(count)%9!=0);val=np.flatnonzero(np.arange(count)%9==0)
    measured=train[train<600]
    mixed=np.array([i for i in measured if y[i,legal[i],0].min()<y[i,legal[i],0].max()])
    net=model();opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.01)
    history=[];best=-1.
    for step in range(1,steps+1):
        ix=np.r_[rng.choice(train,64),rng.choice(measured,24),rng.choice(mixed,16)] if len(mixed) else rng.choice(train,100)
        logits=net(x[ix]);target=y[ix];mask=legal[ix,:,None] & (target>=0)
        loss=F.binary_cross_entropy_with_logits(logits[mask],target[mask])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%150==0 or step==steps:
            with torch.inference_mode():
                z=net(x[val]).sigmoid();selected=(.55*z[:,:,0]+.22*z[:,:,1]+.23*z[:,:,2]).masked_fill(~legal[val],-1).argmax(1)
                actual=y[val,selected]
                physical=float(actual[actual[:,0]>=0,0].mean())
                viable=float(actual[:,1].mean())
                observed=legal[val] & (y[val,:,0]>=0)
                err=float(((z[:,:,0]-y[val,:,0])**2)[observed].mean())
            score=physical+.2*viable-.15*err;history.append([step,physical,viable,err])
            if score>best:
                best=score;torch.save(net.state_dict(),HERE/"initial-scenarios.pt")
    (HERE/"initial-scenarios-fit.json").write_text(json.dumps(dict(maps=count,mixed_train=len(mixed),measured_train=len(measured),history=history),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("op",choices=("collect","fit"));p.add_argument("left",type=int);p.add_argument("right",type=int)
    a=p.parse_args();(collect if a.op=="collect" else fit)(a.left,a.right)
