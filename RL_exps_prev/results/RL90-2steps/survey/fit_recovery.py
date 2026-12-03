"""Learn on actual corrected prefixes and terminal returns from a separate sibling rollout."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from recovery_student import HERE,Recovery
from directional import rotate,action_map


def read(first_n):
    packs=[{k:[] for k in ("image","mask","safe","best","prior","edited")} for _ in range(2)]
    physical=[[] for _ in range(2)]
    for i in range(first_n):
        g=int(i%7==0);target=packs[g]
        with np.load(HERE/"recovery-rollin"/f"{i:05}.npz") as d:
            if len(d["image"]):
                for k in target:target[k].append(d[k])
        if i<600:
            with np.load(HERE/"early-physical-data"/f"{i:05}.npz") as d:
                for raw,perm,q,y in zip(d["image"],d["perm"],d["prior"],d["labels"]):
                    prior=np.empty(8,np.float32);prior[perm]=np.clip(q-q.max(),-12,0)
                    ry=np.empty(8,np.int8);ry[perm]=y
                    physical[g].append((raw,prior,ry))
    return [{k:np.concatenate(v) for k,v in pack.items()} for pack in packs],[
        [np.stack(k) for k in zip(*split)] for split in physical]


def predict(net,raw,q,t,device):
    mapping=action_map(t)
    base=torch.as_tensor(q,device=device)
    turned=torch.empty_like(base);turned[:,mapping]=base
    return net(rotate(torch.as_tensor(raw,device=device),t),turned)[:,mapping]


def fit(n,updates):
    (train,valid),(terminal,held)=read(n)
    rng=np.random.default_rng(29113051);torch.manual_seed(29113051);torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=Recovery().to(device)
    params=torch.load(HERE/"opening.pt",map_location=device,weights_only=True)
    net.body.load_state_dict({k[5:]:v for k,v in params.items() if k.startswith("body.")})
    opt=torch.optim.AdamW(net.parameters(),lr=.00022,weight_decay=.02)
    unsafe=np.flatnonzero(train["edited"])
    mixed=np.flatnonzero((train["mask"]&~train["safe"]).any(1))
    tmix=np.flatnonzero((terminal[2]==0).any(1)&(terminal[2]==1).any(1))
    history=[];top=-1.e9
    for step in range(1,updates+1):
        ix=np.r_[rng.integers(len(train["image"]),size=48),rng.choice(mixed,32),rng.choice(unsafe,28)]
        t=int(rng.integers(8));out=predict(net,train["image"][ix],train["prior"][ix],t,device)
        mask=torch.as_tensor(train["mask"][ix],device=device)
        truth=torch.as_tensor(train["safe"][ix],device=device)
        optimal=torch.as_tensor(train["best"][ix],device=device)
        loss=F.binary_cross_entropy_with_logits(out[:,:,0][mask],truth[mask].float())
        weights=optimal.float();weights/=weights.sum(1,keepdim=True).clamp_min(1)
        loss-=.35*(weights*out[:,:,1].masked_fill(~mask,-1e4).log_softmax(1)).sum(1).mean()
        k=np.r_[rng.integers(len(terminal[0]),size=32),rng.choice(tmix,32)]
        p=predict(net,terminal[0][k],terminal[1][k],t,device)[:,:,2]
        y=torch.as_tensor(terminal[2][k],device=device)
        loss+=.32*F.binary_cross_entropy_with_logits(p[y>=0],y[y>=0].float())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if step%150:continue
        with torch.no_grad():
            pred=np.concatenate([predict(net,valid["image"][i:i+128],valid["prior"][i:i+128],0,device).cpu().numpy()
                                 for i in range(0,len(valid["image"]),128)])
            p=np.concatenate([predict(net,held[0][i:i+128],held[1][i:i+128],0,device).cpu().numpy()
                              for i in range(0,len(held[0]),128)])
        chosen=np.where(valid["mask"],pred[:,:,0],-1e6).argmax(1)
        before=valid["safe"][np.arange(len(chosen)),valid["prior"].argmax(1)]
        now=valid["safe"][np.arange(len(chosen)),chosen]
        resc=int((~before&now).sum());lost=int((before&~now).sum())
        original=held[2][np.arange(len(p)),held[1].argmax(1)]
        next_a=np.where(held[2]>=0,p[:,:,2],-1e6).argmax(1)
        new=held[2][np.arange(len(p)),next_a]
        g=int((new>original).sum());l=int((new<original).sum())
        history.append([step,resc,lost,g,l])
        score=(resc-lost)/len(chosen)+.35*(g-l)/len(p)
        if score>top:
            top=score;torch.save({k:x.detach().cpu() for k,x in net.state_dict().items()},HERE/"recovery-student.pt")
        print(history[-1],flush=True)
    meta=dict(maps=n,train=len(train["image"]),map_validation=len(valid["image"]),actual_interventions=len(unsafe),
              partially_unsafe=len(mixed),mixed_terminal=len(tmix),history=history)
    (HERE/"recovery-fit.json").write_text(json.dumps(meta,indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--maps",type=int,default=2400)
    ap.add_argument("--updates",type=int,default=1800);a=ap.parse_args();fit(a.maps,a.updates)
