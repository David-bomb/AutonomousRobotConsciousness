"""Fit matched discriminators and verify their weighting on entire previously held geometries."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from layout_weights import design,ratios


def load():
    fit=[[],[],[],[]];held=[];counts=[0,0];clean=set()
    for i in range(2400,4000):
        with np.load(SURVEY/"density-pairs"/f"{i:05}.npz") as z:
            g=str(z["geometry"]);assert g not in clean;clean.add(g)
            group=int(i%7==0);counts[group]+=1;times=np.unique(z["t"])
            x,p,m,own,legal,num,t=(z[k] for k in ("x","public","mask","own","legal","num","t"))
            for j in times:
                take=t==j;ids=num[take];size=len(ids)-1;assert ids[0]==0
                if group:
                    held.append((i,int(j),x[take],p[take],m[take],own[take][0],legal[take][0]))
                elif size:
                    for target,val in zip(fit,(x[take],p[take],(ids==0).astype(float),
                                               np.where(ids==0,1.,1/size)/len(times))):target.append(val)
    return [np.concatenate(a) for a in fit],held,counts


def train(a,y,mass):
    center=np.average(a,axis=0,weights=mass);scale=np.sqrt(np.average((a-center)**2,axis=0,weights=mass)).clip(.04)
    design=torch.tensor(((a-center)/scale).clip(-5,5),dtype=torch.float32);truth=torch.tensor(y,dtype=torch.float32)
    coef=torch.zeros(a.shape[1],requires_grad=True);bias=torch.zeros(1,requires_grad=True)
    opt=torch.optim.Adam([coef,bias],lr=.025);rng=np.random.default_rng(291139601)
    for t in range(700):
        idx=rng.choice(len(y),192,p=mass/mass.sum());pred=design[idx]@coef+bias
        loss=F.binary_cross_entropy_with_logits(pred,truth[idx])+.018*coef.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    return center,scale,coef.detach().numpy(),bias.detach().numpy()


def main():
    torch.set_num_threads(1);fit,held,counts=load();x,p,y,w=fit
    params=[];flat={}
    for j in (0,1):
        spec=train(design(x,p,bool(j)),y,w);params.append(spec)
        for k,v in zip(("mean","scale","coef","bias"),spec):flat[f"{j}_{k}"]=v
    weights=SURVEY/"density-ratios.npz"
    if weights.exists():
        with np.load(weights) as old:assert all(np.allclose(v,old[k],atol=1e-7) for k,v in flat.items())
    else:np.savez(weights,**flat)
    metrics={};fixed=[];counter=0
    for i,t,x,pub,mask,own,legal in held:
        if len(x)==1:continue
        counter+=1;truth=mask[0,t%2].astype(bool)
        ws=[np.ones(len(x)),*(ratios(x,pub,spec,bool(j),1.) for j,spec in enumerate(params))]
        rec={}
        for tag,weights_all in zip(("uniform","shape","shape_dfs"),ws):
            ratio=weights_all[1:]**.5;est=np.average(mask[1:].mean(1),axis=0,weights=ratio)
            best=np.where(legal,est,-1).argmax();a=int(best) if len(ratio)>=2 and est[best]-est[own]>=.20 else int(own)
            s=metrics.setdefault(tag,dict(states=0,legal=0,sse=0.,better=0,worse=0,changed=0,discrimination=0.,effective_worlds=0.))
            s["states"]+=1;s["legal"]+=int(legal.sum());s["sse"]+=float(((truth[legal]-est[legal])**2).sum())
            s["better"]+=int(truth[a] and not truth[own]);s["worse"]+=int(truth[own] and not truth[a]);s["changed"]+=int(a!=own)
            s["discrimination"]+=float(((weights_all[0]>weights_all[1:])+.5*(weights_all[0]==weights_all[1:])).mean())
            s["effective_worlds"]+=float(ratio.sum()**2/(ratio@ratio));rec[tag]=a
        fixed.append([i,t,int(own),rec])
    for s in metrics.values():
        s["brier"]=s["sse"]/s["legal"];s["actual_beats_matched_proposal"]=s["discrimination"]/s["states"]
        s["mean_effective_worlds"]=s["effective_worlds"]/s["states"]
    out=dict(plan=digest(HERE/"density-worlds-plan.json"),weights=digest(weights),geometries=counts,
             fit_rows=len(y),held_states=len(held),held_with_samples=counter,metrics=metrics,decisions=fixed)
    put(SURVEY/"density-ratios-fit.json",encode(out));print(counts,len(y),len(held),metrics,flush=True)


if __name__=="__main__":main()
