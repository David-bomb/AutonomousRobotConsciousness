"""Train the repair-to-fuel movement heads on physical post-repair forks."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from fit_recovery import predict
from recovery_student import HERE,Recovery


def samples(n):
    groups=[[],[]]
    keys=("image","prior","mask","labels","own")
    for i in range(n):
        with np.load(HERE/"second-leg-data"/f"{i:05}.npz") as data:
            if len(data["image"]):
                groups[int(i%7==0)].append(tuple(data[k] for k in keys))
    return [tuple(np.concatenate(column) for column in zip(*group)) for group in groups]


def train(n,steps):
    train,validation=samples(n)
    images,prior,mask,y,own=train
    difficult=np.flatnonzero((mask & (y[:,:,0]==0)).any(1))
    edits=np.flatnonzero(y[np.arange(len(own)),own,0]==0)
    seed=29113081
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=Recovery().to(device)
    pretrained=torch.load(HERE/"opening.pt",map_location=device,weights_only=True)
    net.body.load_state_dict({key[5:]:value for key,value in pretrained.items() if key.startswith("body.")})
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00022,weight_decay=.02)
    history=[]
    for step in range(1,steps+1):
        ix=np.r_[rng.integers(len(images),size=64),rng.choice(difficult,32),rng.choice(edits,24)]
        out=predict(net,images[ix],prior[ix],int(rng.integers(8)),device)
        legal=torch.as_tensor(mask[ix],device=device)
        target=torch.as_tensor(y[ix],device=device).float()
        errors=F.binary_cross_entropy_with_logits(out[legal],target[legal],reduction="none")
        loss=(errors*errors.new_tensor([1.,.75,.75])).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        optimizer.step()
        if step%200:continue
        x,q,m,labels,baseline=validation
        with torch.no_grad():
            scores=np.concatenate([predict(net,x[j:j+128],q[j:j+128],0,device).cpu().numpy()
                                   for j in range(0,len(x),128)])
        moves=np.where(m,scores[:,:,0],-1e6).argmax(1)
        idx=np.arange(len(moves))
        change=labels[idx,moves,0].astype(int)-labels[idx,baseline,0].astype(int)
        history.append(dict(updates=step,gain=int((change==1).sum()),loss=int((change==-1).sum())))
        print(history[-1],flush=True)
    torch.save({k:p.detach().cpu() for k,p in net.state_dict().items()},HERE/"second-leg.pt")
    (HERE/"second-leg-fit.json").write_text(json.dumps(dict(maps=n,train=len(images),validation=len(validation[0]),
        mixed=len(difficult),incumbent_unsafe=len(edits),history=history),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--maps",type=int,default=2400)
    p.add_argument("--steps",type=int,default=1600)
    a=p.parse_args();train(a.maps,a.steps)
