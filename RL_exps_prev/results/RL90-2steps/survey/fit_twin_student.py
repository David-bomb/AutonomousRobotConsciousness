"""Paired training differing only in target labels at identically observable training states."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from fit_recovery import predict
from twin_student import HERE,Twin


def load_data(n):
    result=[[[],[]],[[],[]]]
    for i in range(n):
        g=int(i%7==0)
        with np.load(HERE/"recovery-rollin"/f"{i:05}.npz") as state:
            if len(state["image"]):
                y=np.stack([state["safe"],state["best"],state["safe"],state["safe"]],axis=2).astype(np.float32)
                result[g][0].append((state["image"],state["prior"],state["mask"],y,y))
        source=HERE/"twin-observations"/f"{i:05}"
        r=json.loads(source.with_suffix(".json").read_bytes())
        with np.load(source.with_suffix(".npz")) as data:
            xs=[];qs=[];ms=[];ys=[];alternatives=[]
            for j,frame in enumerate(r["frames"]):
                possible=[frame["base"],*frame["variants"]]
                ordinary=[v for v in possible if not v.get("enriched")]
                perm=data["perm"][j];q=data["prior"][j]
                def unpack(group,key):
                    physical=np.asarray([[bool(v[key]&(1<<a)) for a in range(8)] for v in group],np.float32)
                    canon=np.empty_like(physical);canon[:,perm]=physical
                    return canon
                original=unpack([frame["base"]],"safe")[0];best=unpack([frame["base"]],"best")[0]
                y=np.stack([original,best,original,original],axis=1)
                allsafe=unpack(possible,"safe")
                other=np.stack((unpack(ordinary,"safe").mean(0),unpack(ordinary,"best").mean(0),
                                allsafe.min(0),allsafe.max(0)),axis=1)
                mask=np.empty(8,bool);mask[perm]=q>-1e5
                prior=np.empty(8,np.float32);prior[perm]=np.clip(q-q.max(),-12,0)
                xs.append(data["image"][j]);qs.append(prior);ms.append(mask);ys.append(y);alternatives.append(other)
            if xs:result[g][1].append(tuple(map(np.stack,(xs,qs,ms,ys,alternatives))))
    return [[tuple(np.concatenate(v) for v in zip(*side)) for side in split] for split in result]


def train(family,n,steps):
    (actual,twins),(val,check)=load_data(n)
    seed=29113071;torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=Twin().to(device)
    prev=torch.load(HERE/"opening.pt",weights_only=True,map_location=device)
    net.body.load_state_dict({k[5:]:p for k,p in prev.items() if k.startswith("body.")})
    opt=torch.optim.AdamW(net.parameters(),lr=.00022,weight_decay=.015)
    hard=np.flatnonzero(np.any(actual[2] & (actual[3][:,:,0]<.5),axis=1))
    contrast=np.flatnonzero(np.any(twins[2] & (twins[4][:,:,2]!=twins[4][:,:,3]),axis=1))
    history=[]
    target_index=4 if family=="augmented" else 3
    for s in range(1,steps+1):
        i=np.r_[rng.integers(len(actual[0]),size=48),rng.choice(hard,36)]
        j=np.r_[rng.integers(len(twins[0]),size=30),rng.choice(contrast,18)]
        r=[np.concatenate((actual[k][i],twins[k][j])) for k in (0,1,2,target_index)]
        out=predict(net,r[0],r[1],int(rng.integers(8)),device)
        mask=torch.as_tensor(r[2],device=device);y=torch.as_tensor(r[3],device=device)
        raw=F.binary_cross_entropy_with_logits(out[mask],y[mask],reduction="none")
        loss=(raw*raw.new_tensor([1.,.6,.55,.55])).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if s%200:continue
        with torch.no_grad():
            values=[]
            for batch in (val,check):
                z=np.concatenate([predict(net,batch[0][k:k+128],batch[1][k:k+128],0,device).sigmoid().cpu().numpy()
                                  for k in range(0,len(batch[0]),128)])
                values.append([float(np.mean((z[batch[2]]-batch[jj][batch[2]])**2)) for jj in (3,4)])
        history.append([s,values]);print(family,history[-1],flush=True)
    # The update count is fixed and common across both arms.
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},HERE/("twin-"+family+".pt"))
    (HERE/("twin-"+family+"-fit.json")).write_text(json.dumps(dict(steps=steps,maps=n,actual=len(actual[0]),
        twins=len(twins[0]),contrast=len(contrast),validation=[len(val[0]),len(check[0])],history=history),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family",choices=("original","augmented"))
    p.add_argument("--maps",type=int,default=2400);p.add_argument("--steps",type=int,default=1600)
    a=p.parse_args();train(a.family,a.maps,a.steps)
