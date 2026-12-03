"""Fit action-conditioned completion, budget and travel-cost estimates on other training maps."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from atlas_data import DEST
from fit_atlas import flip_image,flip_state
from directional import action_map
from rotor_returns import OUT
from rotor_return_policy import HERE,RouteAtlas


def data(count):
    packs=[dict(image=[],state=[],labels=[]) for _ in range(2)]
    for i in range(count):
        f=f"{i:05}.npz"
        with np.load(DEST/f) as v,np.load(OUT/f) as physical:
            assert str(v["geometry"])==str(physical["geometry"])
            n=len(v["image"])
            if not n:continue
            lab=physical["labels"].copy()
            assert n==len(lab)
            cost=lab[:,:,:,5]
            best=np.where(cost<0,30000,cost).min((1,2))
            lab[:,:,:,5]=np.where(cost<0,-1,(cost<30000)&(cost<=best[:,None,None]+4))
            obj=packs[int(i%13==0)]
            obj["image"].append(v["image"])
            obj["state"].append(v["state"])
            obj["labels"].append(lab.astype(np.int8))
    return [{k:np.concatenate(x) for k,x in bag.items()} for bag in packs]


def train(steps):
    tr,val=data(2400)
    torch.manual_seed(29112861)
    torch.set_num_threads(1)
    rng=np.random.default_rng(29112861)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=RouteAtlas().to(device)
    base=torch.load(HERE/"global-atlas.pt",map_location="cpu",weights_only=True)
    out=net.load_state_dict({k:v for k,v in base.items() if not k.startswith("read.3.")},strict=False)
    assert set(out.missing_keys)=={"read.3.weight","read.3.bias"} and not out.unexpected_keys
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.01)
    def groups(y):
        viable=y[:,:,:,0].max(2)
        return np.flatnonzero((viable==1).any(1)&(viable==0).any(1))
    hard=groups(tr["labels"])
    hv=groups(val["labels"])
    probe=np.r_[rng.choice(len(val["state"]),min(1800,len(val["state"])),replace=False),hv]
    history=[]
    best=-1
    for step in range(1,steps+1):
        ix=np.r_[rng.integers(len(tr["state"]),size=48),rng.choice(hard,32)]
        x,z,y=[torch.as_tensor(tr[k][ix],device=device) for k in ("image","state","labels")]
        t=int(rng.integers(8))
        _,ev=net(flip_image(x,t),flip_state(z,t))
        out=ev[:,action_map(t)].reshape(-1,8,2,6)
        mask=y[:,:,:,0]>=0
        loss=F.binary_cross_entropy_with_logits(out[mask],y[mask].float())
        # Fit the ranking between moves whose measured two-option reachability differs.
        viable=y[:,:,:,0].amax(2)
        logit=out[:,:,:,0].amax(2)
        comparisons=(viable[:,:,None]==1)&(viable[:,None,:]==0)
        if comparisons.any():
            loss+=.4*F.softplus(-(logit[:,:,None]-logit[:,None,:])[comparisons]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        if step in (steps//2,steps*4//5):
            for g in optimizer.param_groups:g["lr"]*=.5
        if step%200==0 or step==steps:
            predictions=[]
            with torch.inference_mode():
                for b in np.array_split(probe,(len(probe)+95)//96):
                    _,ev=net(torch.as_tensor(val["image"][b],device=device),torch.as_tensor(val["state"][b],device=device))
                    predictions.append(ev.sigmoid().cpu().numpy().reshape(-1,8,2,6))
            prob=np.concatenate(predictions)
            truth=val["labels"][probe]
            legal=truth[:,:,:,0]>=0
            brier=float(((prob[legal]-truth[legal])**2).mean())
            y=truth[:,:,:,0].max(2)
            mixed=groups(truth)
            choice=np.where(y>=0,prob[:,:,:,0].max(2),-1).argmax(1)
            fraction=float(y[mixed,choice[mixed]].mean())
            metric=fraction-brier
            history.append(dict(step=step,viable=fraction,brier=brier))
            print(history[-1],flush=True)
            if metric>best:
                best=metric
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},HERE/"rotor-return.pt")
    (HERE/"rotor-return-fit.json").write_text(json.dumps(dict(train=len(tr["state"]),validation=len(val["state"]),
        mixed_train=len(hard),mixed_validation=len(hv),history=history),indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=1600)
    train(ap.parse_args().steps)
