"""Fit separate labels for immediate physical viability, future policy risk and actual finishes."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from directional import rotate, action_map
from frontier_model import Frontier, HERE


def load_data(folder):
    packs = [{k:[] for k in ("x","m","y","a","h","returns")} for _ in range(2)]
    for p in sorted((folder/"states").glob("*.npz")):
        target=packs[int(int(p.stem)%11 == 0)]
        with np.load(p) as z:
            if not len(z["a"]):
                continue
            for k in target:
                target[k].append(z[k])
        path=folder/"branches"/p.name
        if path.exists():
            with np.load(path) as b:
                assert np.array_equal(b["a"],target["a"][-1])
                target["returns"][-1]=b["returns"]
    return [{k:np.concatenate(v) for k,v in pack.items()} for pack in packs]


def tensor(data,key,ix,device):
    return torch.from_numpy(data[key][ix]).to(device)


def groups(data):
    m,y,ret=data["m"],data["y"],data["returns"]
    fork=(m & ~y).any(1) & y.any(1)
    contrast=(ret==1).any(1) & (ret==0).any(1)
    return np.flatnonzero(fork),np.flatnonzero(data["h"][:,1]==1),np.flatnonzero(contrast)


def validate(net,data,device):
    scores=[]
    for ix in np.array_split(np.arange(len(data["x"])), max(1,(len(data["x"])+127)//128)):
        with torch.inference_mode():
            scores.append(net(tensor(data,"x",ix,device)).cpu().numpy())
    pred=np.concatenate(scores)
    fork,hazard,returns=groups(data)
    order=np.arange(len(pred))
    move=np.where(data["m"],pred[:,:,0],-np.inf).argmax(1)
    viable=float(data["y"][fork,move[fork]].mean())
    actual=None
    if len(returns):
        idx=np.where(data["returns"][returns]>=0,pred[returns,:,3],-np.inf).argmax(1)
        actual=float(data["returns"][returns,idx].mean())
    hazard_score=pred[order,data["a"],2]
    positives=hazard_score[hazard]
    negatives=hazard_score[data["h"][:,1]==0]
    auc=float(np.searchsorted(np.sort(negatives),positives).mean()/len(negatives))
    return dict(action_viable=viable, branch_success=actual, hazard_auc=auc,
                physical_forks=len(fork), actual_contrasts=len(returns), imminent_losses=len(hazard))


def fit(steps):
    torch.set_num_threads(1)
    torch.manual_seed(241128)
    rng=np.random.default_rng(241128)
    device="cuda" if torch.cuda.is_available() else "cpu"
    tr,val=load_data(HERE/"loss-frontier-data")
    forks,hazards,contrasts=groups(tr)
    assert len(forks) and len(hazards) and len(contrasts)
    net=Frontier().to(device)
    origin=torch.load(HERE/"clone-wave4.pt",map_location=device,weights_only=True)
    net.encoder.load_state_dict({k[5:]:v for k,v in origin.items() if k.startswith("body.")})
    opt=torch.optim.AdamW(net.parameters(),lr=.00022,weight_decay=.01)
    metrics=[]
    best=-1.
    for step in range(steps):
        ix=np.r_[rng.integers(len(tr["a"]),size=64),rng.choice(forks,32),rng.choice(hazards,24),rng.choice(contrasts,16)]
        t=int(rng.integers(8))
        pred=net(rotate(tensor(tr,"x",ix,device),t))[:,action_map(t)]
        m=tensor(tr,"m",ix,device)
        y=tensor(tr,"y",ix,device)
        h=tensor(tr,"h",ix,device).float()
        a=tensor(tr,"a",ix,device).long()
        r=tensor(tr,"returns",ix,device).float()
        hp=pred[torch.arange(len(ix),device=device),a,1:3]
        loss=F.binary_cross_entropy_with_logits(pred[:,:,0][m],y[m].float())
        loss+=.45*F.binary_cross_entropy_with_logits(hp[h>=0],h[h>=0])
        # Only compare actions whose actual continuations from the same physical state were executed.
        rp=pred[:,:,3]
        alt=(r[:,:,None]==1)&(r[:,None,:]==0)
        loss+=.50*F.softplus(-(rp[:,:,None]-rp[:,None,:])[alt]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step+1 in (steps//2,3*steps//4):
            for group in opt.param_groups:group["lr"]*=.45
        if (step+1)%200==0 or step+1==steps:
            metric=validate(net,val,device)
            score=metric["action_viable"]+.25*metric["hazard_auc"]+.15*(metric["branch_success"] or 0.)
            metrics.append(dict(step=step+1,**metric))
            print(metrics[-1],flush=True)
            if score>best:
                best=score
                torch.save({k:v.cpu() for k,v in net.state_dict().items()},HERE/"loss-frontier.pt")
    report=dict(train=len(tr["x"]),validation=len(val["x"]),forks=len(forks),hazards=len(hazards),
                train_branch_contrasts=len(contrasts),metrics=metrics)
    (HERE/"loss-frontier-fit.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=1800)
    fit(p.parse_args().steps)
