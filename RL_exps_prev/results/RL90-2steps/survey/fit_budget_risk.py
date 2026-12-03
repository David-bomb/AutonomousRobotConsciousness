"""Fit the joint one-step resource risk on ordinary snapshots, with whole-geography validation."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from budget_risk import HERE, Risk


def data():
    groups = [[],[]]
    for i in range(2400):
        with np.load(HERE/"budget-risk-data"/f"{i:05}.npz") as d:
            if len(d["own"]):
                groups[int(i%7==0)].append(tuple(d[k] for k in ("features","legal","labels","own")))
    return [tuple(np.concatenate(col) for col in zip(*group)) for group in groups]


def train():
    (x,m,y,own),(hx,hm,hy,ho)=data()
    rng=np.random.default_rng(29113125);torch.manual_seed(29113125)
    torch.set_num_threads(1)
    center=x[m].mean(0);scale=x[m].std(0).clip(.05)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def tensor(value):
        return torch.from_numpy(np.ascontiguousarray(value)).to(device)
    xx=tensor(np.clip((x-center)/scale,-8,8));yy=tensor(y.astype(np.float32))
    mm=tensor(m);hold=tensor(np.clip((hx-center)/scale,-8,8))
    net=Risk(x.shape[-1]).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.015)
    # Draw ordinary snapshots and forks where some genuine movements survive and others fail.
    dead=y[:,:,0]
    mixed=np.flatnonzero((dead&m).any(1) & (~dead&m).any(1))
    assert len(mixed)>25
    weights=tensor(np.array([2.,1.,1.25,.65,.65,.6],np.float32))
    hist=[];best=float("inf")
    for step in range(1,1801):
        ids=np.r_[rng.integers(len(x),size=96),rng.choice(mixed,size=32)]
        mask=mm[ids]
        pred=net(xx[ids]);loss=F.binary_cross_entropy_with_logits(pred,yy[ids],reduction="none")
        loss=(loss[mask]*weights).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%150:continue
        with torch.inference_mode():
            prob=torch.cat([net(batch).sigmoid() for batch in hold.split(512)]).cpu().numpy()
        expected=hy[:,:,0];p=prob[:,:,0];factor=1-(1-prob[:,:,1]*prob[:,:,2])*(1-prob[:,:,3]*prob[:,:,4])
        metric=p*.65+factor*.35
        idx=np.arange(len(ho));base=expected[idx,ho]
        selected=np.where(hm,metric,np.inf).argmin(1);other=expected[idx,selected]
        brier=float(((metric[hm]-expected[hm])**2).mean())
        missed=base & ~other;hurt=~base & other
        score=brier+.15*(other.mean())
        hist.append(dict(updates=step,brier=brier,baseline_dead=int(base.sum()),selected_dead=int(other.sum()),
                         avoided=int(missed.sum()),new_loss=int(hurt.sum())))
        if score<best:
            best=float(score)
            torch.save(dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                            center=torch.from_numpy(center),scale=torch.from_numpy(scale)),HERE/"budget-risk.pt")
    summary=dict(fit_states=len(x),validation_states=len(hx),mixed_fit_states=len(mixed),
                 fit_action_labels=int(m.sum()),validation_action_labels=int(hm.sum()),
                 training_incumbent_dead=int(dead[np.arange(len(x)),own].sum()),
                 validation_geometries_reserved=len(range(0,2400,7)),history=hist)
    (HERE/"budget-risk-fit.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print({k:v for k,v in summary.items() if k!="history"},hist[-1],flush=True)


if __name__=="__main__":
    train()
