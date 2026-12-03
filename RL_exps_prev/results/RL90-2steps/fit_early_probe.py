"""Fit matched shallow and depth-eight regressors by whole training geometry."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from prepare_wave3 import HERE,SURVEY,encode,put,digest
sys.path.insert(0,str(SURVEY))
from probe_student import Head,fields


def load():
    data=[[],[]]
    for i in range(2400):
        with np.load(SURVEY/"early-probe-labels"/f"{i:05}.npz") as d:
            if not len(d["own"]):continue
            for x,q,mask,own,v in zip(*(d[k] for k in ("x","q","legal","own","values"))):
                depth=bool(np.any(v[0,mask]!=v[2,mask]))
                contrast=bool(np.ptp(v[0,mask]) or np.ptp(v[2,mask])) if mask.any() else False
                data[int(i%7==0)].append((fields(x,q),mask,own,v[[0,2]]*.5,(1+3*contrast+12*depth)/len(d["own"]),i))
    return [tuple(np.array(v) for v in zip(*rows)) for rows in data]


def main():
    assert json.loads((SURVEY/"early-probe-labels-2400.json").read_bytes())["qualifies_for_fit"]
    torch.set_num_threads(1);train,valid=load()
    x,m,own,y,w,geoms=train;z,mv,ov,yv,_,gv=valid
    xt=torch.from_numpy(x);mt=torch.from_numpy(m);yt=torch.from_numpy(y.astype(np.float32))
    zt=torch.from_numpy(z);params=[];results=[];predictions=[]
    for seed in (7218,7219):
        for kind in (0,1):
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            model=Head(x.shape[-1]);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02)
            for step in range(900):
                ids=rng.choice(len(x),64,p=w/w.sum());out=model(xt[ids]);target=yt[ids,kind];mask=mt[ids]
                loss=F.binary_cross_entropy_with_logits(out[mask],target[mask]);opt.zero_grad();loss.backward();opt.step()
            model.eval();params.append(model.state_dict())
            with torch.no_grad():prediction=model(zt).sigmoid().numpy()
            predictions.append(prediction);results.append([seed,kind,float(np.square(prediction-yv[:,kind])[mv].mean())])
    weights=SURVEY/"early-probe-heads.pt"
    if weights.exists():
        prev=torch.load(weights,map_location="cpu",weights_only=True)
        assert all(torch.equal(x[k],z[k]) for x,z in zip(prev["models"],params) for k in x)
    else:torch.save(dict(width=x.shape[-1],models=params),weights)
    metrics={};rows=np.arange(len(z));deep=yv[:,1]
    for label,prob in zip(("shallow","deep"),np.asarray(predictions).reshape(2,2,len(z),8).mean(0)):
        best=np.where(mv,prob,-2).argmax(1)
        for margin in (.08,.18,.32):
            act=np.where(prob[rows,best]-prob[rows,ov]>=margin,best,ov)
            diff=deep[rows,act]-deep[rows,ov]
            metrics[label+str(margin)]=dict(changes=int(sum(act!=ov)),better=int(sum(diff>0)),worse=int(sum(diff<0)),
                  net_worlds=int(2*diff.sum()),geometries_better=len(set(gv[diff>0])),geometries_worse=len(set(gv[diff<0])))
    record=dict(plan=digest(HERE/"early-probe-plan.json"),labels=digest(SURVEY/"early-probe-labels-2400.json"),
                weights=digest(weights),training=len(x),validation=len(z),fits=results,held=metrics)
    put(SURVEY/"early-probe-fit.json",encode(record));print(record,flush=True)


if __name__=="__main__":main()
