"""Learn full-map auxiliary fields and reachable route choices from training-only labels."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F

from atlas_data import DEST
from global_atlas import Atlas,HERE,SIDE
from directional import action_map


def data(count):
    packed=[dict(image=[],state=[],labels=[],mapping=[],actual=[],distances=[]) for _ in range(2)]
    for i in range(count):
        dst=packed[int(i%13==0)]
        with np.load(DEST/f"{i:05}.npz") as z:
            n=len(z["image"])
            if not n:continue
            dst["mapping"].append(np.full(n,len(dst["actual"]),np.int32))
            for k in ("image","state","labels"):dst[k].append(z[k])
            for k in ("actual","distances"):dst[k].append(z[k])
    return [{k:(np.stack(a) if k in ("actual","distances") else np.concatenate(a)) for k,a in s.items()} for s in packed]


def flip_image(x,t):
    if t&1:x=x.transpose(-1,-2)
    if t&2:x=x.flip([-1])
    if t&4:x=x.flip([-2])
    return x


def flip_state(z,t):
    z=z.clone()
    if t&1:z[:,[0,1,2,3]]=z[:,[1,0,3,2]]
    if t&2:z[:,0]=SIDE-1-z[:,0];z[:,2]=-z[:,2]
    if t&4:z[:,1]=SIDE-1-z[:,1];z[:,3]=-z[:,3]
    return z


def measured(model,val,ix,device):
    totals=np.zeros(7,float)
    for b in np.array_split(ix,(len(ix)+95)//96):
        x,z,y=[torch.as_tensor(val[k][b],device=device) for k in ("image","state","labels")]
        with torch.inference_mode():_,e=model(x,z)
        e=e.cpu().numpy();y=y.cpu().numpy()
        legal=y[:,:,0]>=0
        for j in range(3):
            active=(y[:,:,j]==1).any(1)
            action=np.where(legal,e[:,:,j],-1.e8).argmax(1)
            totals[j]+=(y[np.arange(len(b)),action,j]==1)[active].sum()
            totals[3+j]+=active.sum()
        idx=np.arange(len(b))
        mixed=(y[:,:,3]==1).any(1)&(y[:,:,3]==0).any(1)
        a=np.where(legal,.7*e[:,:,3]+.3*e[:,:,4],-1.e8).argmax(1)
        totals[6]+=(y[idx,a,3][mixed]==1).sum()
    y=val["labels"][ix]
    mixed=(y[:,:,3]==1).any(1)&(y[:,:,3]==0).any(1)
    return dict(descending=(totals[:3]/totals[3:6]).tolist(),viable=float(totals[6]/mixed.sum()),mixed=int(mixed.sum()))


def fit(count,steps):
    torch.set_num_threads(1);torch.manual_seed(281126)
    rng=np.random.default_rng(281126)
    tr,val=data(count)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=Atlas().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.012)
    yt=tr["labels"]
    mixed=np.flatnonzero((yt[:,:,3]==0).any(1)&(yt[:,:,3]==1).any(1))
    sample=rng.choice(len(val["state"]),min(2000,len(val["state"])),replace=False)
    history=[]
    best=-1.
    for step in range(1,steps+1):
        i=np.r_[rng.integers(len(yt),size=48),rng.choice(mixed,24)]
        world=tr["mapping"][i]
        x,z,y=[torch.as_tensor(tr[k][i],device=device) for k in ("image","state","labels")]
        truth=torch.as_tensor(tr["distances"][world],device=device)
        physical=torch.as_tensor(tr["actual"][world],device=device)
        t=int(rng.integers(8))
        x=flip_image(x,t);z=flip_state(z,t)
        truth=flip_image(truth,t);physical=flip_image(physical,t)
        maps,edges=model(x,z)
        edges=edges[:,action_map(t)]
        mask=y[:,:,0]>=0
        flat=F.binary_cross_entropy_with_logits(edges[mask],y[mask].float(),reduction="none")
        loss=(flat*flat.new_tensor([.75,.75,.35,1.4,1.1])).mean()
        # Hidden wall and route lengths are targets used only by the training loss.
        unseen=x==0
        walls=(physical==1).float()
        loss+=.35*F.binary_cross_entropy_with_logits(maps[:,0][unseen],walls[unseen])
        surface=(truth<255) & (x[:,None]!=6)
        loss+=.5*F.smooth_l1_loss(maps[:,1:4][surface],torch.log1p(truth.float()[surface])/4.,beta=.12)
        legal=y[:,:,0]>=0
        optimal=y[:,:,4]==1
        usable=optimal.any(1)
        if usable.any():
            best_score=edges[:,:,4].masked_fill(~optimal,-1.e8).logsumexp(1)
            normal=edges[:,:,4].masked_fill(~legal,-1.e8).logsumexp(1)
            loss+=.40*(normal-best_score)[usable].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step in (int(.58*steps),int(.83*steps)):
            for group in opt.param_groups:group["lr"]*=.45
        if step%250==0 or step==steps:
            m=measured(model,val,sample,device)
            score=m["viable"]+.5*np.mean(m["descending"])
            history.append(dict(step=step,**m));print(history[-1],flush=True)
            if score>best:
                best=score
                torch.save({k:v.cpu() for k,v in model.state_dict().items()},HERE/"global-atlas.pt")
    out=dict(geometries=count,train=len(yt),validation=len(val["state"]),mixed_train=len(mixed),history=history)
    (HERE/"global-atlas-fit.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--count",type=int,default=6000);p.add_argument("--steps",type=int,default=2250)
    a=p.parse_args();fit(a.count,a.steps)
