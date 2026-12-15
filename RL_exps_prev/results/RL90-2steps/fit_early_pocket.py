"""Fit per-direction pocket probabilities on real training mazes and score disjoint geometry groups."""
from collections import Counter
import sys
import numpy as np
import torch
from torch.nn import functional as F
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from early_pocket import network


def load(begin,end):
    parts=[[],[],[],[],[]];geometries=set();count=Counter()
    for i in range(begin,end):
        with np.load(SURVEY/"early-pocket-data"/f"{i:05}.npz") as z:
            g=str(z["geometry"]);assert g not in geometries;geometries.add(g)
            count["maps"]+=1;count["eligible_snapshots"]+=int(z["eligible"])
            if not len(z["own"]):continue
            count["supported_maps"]+=1
            for items,k in zip(parts[:4],("x","y","legal","own")):items.append(z[k])
            parts[4].append(np.full(len(z["own"]),1/len(z["own"])))
    x,y,legal,own,mass=map(np.concatenate,parts)
    count["samples"]=len(own);count["actions"]=int(legal.sum())
    count["true_pocket"]=int(y[legal].sum());count["w9_pocket"]=int(y[np.arange(len(y)),own].sum())
    return x,y,legal,own,mass,geometries,count


def main():
    torch.set_num_threads(1);torch.manual_seed(291147631)
    x,y,legal,own,mass,fit,c=load(1600,3400)
    a,b,m,o,_,held,h=load(3400,4000)
    assert len(fit)==1800 and len(held)==600 and fit.isdisjoint(held)
    raw=x[legal];weights=np.broadcast_to((mass/legal.sum(1))[:,None],legal.shape)[legal].copy()
    center=np.average(raw,weights=weights,axis=0).astype(np.float32)
    scale=np.sqrt(np.average((raw-center)**2,weights=weights,axis=0)).clip(.06).astype(np.float32)
    xx=torch.from_numpy(((x-center)/scale).clip(-6,6));target=torch.tensor(y,dtype=torch.float32);mask=torch.from_numpy(legal)
    model=network(x.shape[-1]);optim=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.004)
    choices=np.random.default_rng(291147631)
    for j in range(700):
        idx=choices.choice(len(x),128,replace=True,p=mass/mass.sum())
        pred=model(xx[idx]).squeeze(-1)
        cost=F.binary_cross_entropy_with_logits(pred,target[idx],reduction="none")
        cost=((cost*mask[idx]).sum(1)/mask[idx].sum(1)).mean()
        optim.zero_grad();cost.backward();optim.step()
    model.eval()
    data=dict(dim=x.shape[-1],state=model.state_dict(),mean=torch.from_numpy(center),scale=torch.from_numpy(scale))
    checkpoint=SURVEY/"early-pocket.pt"
    if checkpoint.exists():
        old=torch.load(checkpoint,weights_only=True,map_location="cpu")
        assert all(torch.equal(old["state"][k],v) for k,v in data["state"].items())
        assert torch.equal(old["mean"],data["mean"]) and torch.equal(old["scale"],data["scale"])
    else:torch.save(data,checkpoint)
    with torch.no_grad():net=model(torch.from_numpy(((a-center)/scale).clip(-6,6))).squeeze(-1).sigmoid().numpy()
    rates=a[:,:,0];s=a[:,0,10]>0;w=np.arange(len(o));stats={}
    for tag,risk in (("hypotheses",rates),("learned",net),("combined",np.where(s[:,None],(net+rates)/2,net))):
        actual=b[w,o].astype(bool);r=risk[w,o];thresholds={}
        for cut in (.60,.82):
            k=r>=cut;thresholds[str(cut)]=dict(selected=int(k.sum()),true=int((k & actual).sum()),missed=int((~k & actual).sum()))
        stats[tag]=dict(brier=float(np.square(risk[m]-b[m]).mean()),
                        w9_brier=float(np.square(r-actual).mean()),thresholds=thresholds)
    from pack_selection_runs import archive
    archive("early-pocket-training-labels",list((SURVEY/"early-pocket-data").glob("*.npz")))
    out=dict(fit=c,held=h,held_with_hypothesis=int(s.sum()),metrics=stats,
             plan=digest(HERE/"early-pocket-plan.json"),weights=digest(checkpoint),archive=digest(HERE/"early-pocket-training-labels.zip"))
    put(SURVEY/"early-pocket-fit.json",encode(out));print(out,flush=True)


if __name__=="__main__":main()
