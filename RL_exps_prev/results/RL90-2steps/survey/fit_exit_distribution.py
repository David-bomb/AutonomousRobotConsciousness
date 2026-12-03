"""Fit and validate the exit-distance distribution on disjoint training geometries."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from exit_distribution import HERE, LAST_BIN, ExitNet, bounded_logits, tail


def data():
    pieces=[]
    for lo in range(0,6000,100):
        with np.load(HERE/"exit-distribution-data"/f"{lo:05}.npz") as d:
            pieces.append(tuple(d[k] for k in ("x","cost","target","fuel","map")))
    return tuple(np.concatenate(k) for k in zip(*pieces))


def fit():
    x,c,y,fuel,ids=data()
    train=ids%7!=0;hold=~train
    center=x[train].mean(0);scale=x[train].std(0).clip(.04)
    torch.manual_seed(29113132);torch.set_num_threads(1);rng=np.random.default_rng(29113132)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor=lambda a:torch.from_numpy(np.ascontiguousarray(a)).to(device)
    feat=tensor(np.clip((x-center)/scale,-8,8));bounds=tensor(c)
    residual=tensor((y-c[:,0]).clip(0,LAST_BIN).astype(np.int64))
    dx=torch.arange(LAST_BIN+1,device=device)
    net=ExitNet(x.shape[1]).to(device);optimizer=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.012)
    eligible=np.flatnonzero(train);held=np.flatnonzero(hold)
    history=[];best=float("inf")
    for step in range(1,2401):
        ix=rng.choice(eligible,384)
        raw=bounded_logits(net(feat[ix]),bounds[ix]);target=residual[ix]
        prob=raw.softmax(-1)
        crps=((prob.cumsum(1)-(dx[None]>=target[:,None]).float())**2).sum(1).mean()
        loss=F.cross_entropy(raw,target)+.065*crps
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if step%200:continue
        with torch.inference_mode():
            pred=torch.cat([bounded_logits(net(feat[part]),bounds[part]).softmax(-1).cpu()
                            for part in np.array_split(held,(len(held)+511)//512)]).numpy()
        threshold=tail(pred,c[held],fuel[held])
        truth=y[held]>fuel[held]
        med=(pred.cumsum(1)>=.5).argmax(1)+c[held,0]
        brier=float(np.mean((threshold-truth)**2));mae=float(np.abs(med-y[held]).mean())
        score=brier+mae/300
        history.append(dict(step=step,brier=brier,mean_absolute_error=mae,
                            median_absolute_error=float(np.median(abs(med-y[held]))),
                            within_one=int((abs(med-y[held])<=1).sum())))
        if score<best:
            best=score
            torch.save(dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                            center=torch.from_numpy(center),scale=torch.from_numpy(scale)),HERE/"exit-distribution.pt")
    hard=y[held]>fuel[held]
    fixed=[dict(mae=float(abs(c[held,k]-y[held]).mean()),
                brier=float(np.mean(((c[held,k]>fuel[held]).astype(float)-hard)**2))) for k in range(c.shape[1])]
    report=dict(train_actions=int(train.sum()),held_actions=int(hold.sum()),training_maps=len(set(ids[train].tolist())),
                held_maps=len(set(ids[hold].tolist())),fixed_costs=fixed,history=history,
                selected=min(history,key=lambda s:s["brier"]+s["mean_absolute_error"]/300))
    (HERE/"exit-distribution-fit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print({k:report[k] for k in ("train_actions","held_actions","training_maps","held_maps","selected")},flush=True)


if __name__=="__main__":
    fit()
