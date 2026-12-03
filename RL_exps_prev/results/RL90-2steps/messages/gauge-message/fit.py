"""Matched supervised action models for exact-length graph and graph-free inputs."""
from common import HERE,read,write,restore,sha
from graph import args,masses,signals
from features import public_features,fused
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
FAMILIES=("connected","disconnected","uniform")

def dataset():
    theta=np.array(read(HERE/"edges.json")["theta"]);records=read(HERE/"examples.json")["records"]
    rows,learned,uniform,y,meta=[],[],[],[],[]
    for mi,(name,g,split,_,_) in enumerate(records):
        obj=read(HERE/"observations"/(name+".json"))
        for step,snap,old,target in obj["samples"]:
            v=restore(snap);p=args(v,old)
            rows.append(public_features(v,old))
            learned.append(signals(masses(p,theta)));uniform.append(signals(masses(p,np.zeros(7))))
            y.append(target);meta.append([mi,("train","valid","test").index(split),int(obj["actions"][step]),
                                         step, v.fuel_distance,v.repair_distance,v.fuel,v.health])
        if (mi+1)%300==0:print("features",mi+1,flush=True)
    return tuple(np.stack(x) for x in (rows,learned,uniform,y,meta))

def make_model(n):
    return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,40),nn.ReLU(),nn.Linear(40,3))

def train_head(x,y,meta):
    mask=y!=-9
    train=mask&(meta[:,1]==0)[:,None,None];valid=mask&(meta[:,1]==1)[:,None,None]
    xt=torch.from_numpy(x[train]);yt=torch.from_numpy((y[train]+1).astype(np.int64))
    xv=torch.from_numpy(x[valid]);yv=torch.from_numpy((y[valid]+1).astype(np.int64))
    torch.manual_seed(84163);net=make_model(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=2e-4)
    gen=torch.Generator().manual_seed(818);best=1e9;weights=None;losses=[]
    for ep in range(18):
        net.train()
        if ep in (10,15):
            for group in opt.param_groups:group["lr"]*=.5
        for ids in torch.randperm(len(yt),generator=gen).split(512):
            opt.zero_grad();loss=nn.functional.cross_entropy(net(xt[ids]),yt[ids]);loss.backward();opt.step()
        net.eval()
        with torch.no_grad():
            val=nn.functional.cross_entropy(net(xv),yv).item()
        losses.append(val)
        if val<best:best=val;weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(weights);net.eval()
    return net,losses

def predict(net,x):
    with torch.no_grad():
        return torch.cat([torch.softmax(net(torch.from_numpy(a)),dim=-1) for a in np.array_split(x,max(1,len(x)//2000))]).numpy()

def report(probs,y,meta):
    valid=y!=-9;n=len(y);idx=np.arange(n);out={}
    for t in (0,1):
        truth=y[:,t];mask=valid[:,t]
        down=(probs[:,t,:,2]-.05*probs[:,t,:,0]).copy();down[~mask]=-99
        best=down.argmax(axis=-1);inc=meta[:,2]
        name="FR"[t];d=meta[:,4+t];stock=meta[:,6+t]*(1+t)
        for label,subset in (("all",np.ones(n,bool)),("choice",mask.sum(axis=1)>1),
              ("choice-within-cap",(mask.sum(axis=1)>1)&(d<=32)),("start",(meta[:,3]==0)&(mask.sum(axis=1)>1)),
              ("tight",(stock-d<=3)&(stock-d>=0)&(mask.sum(axis=1)>1))):
            active=subset&(truth==1).any(axis=1)
            hit=(truth[idx,best]==1);w9=truth[idx,inc]==1
            keep=mask&active[:,None]
            if not active.any():continue
            good=np.maximum(1e-12,np.take_along_axis(probs[:,t],np.maximum(truth+1,0)[...,None],axis=-1)[...,0])
            out[name+"/"+label]=dict(states=int(active.sum()),correct=int(hit[active].sum()),w9_correct=int(w9[active].sum()),
                     over_w9=int((active&hit&~w9).sum()),under_w9=int((active&~hit&w9).sum()),
                     nll=float(-np.log(good[keep]).mean()),actions=int(keep.sum()),
                     action_accuracy=float((probs[:,t].argmax(axis=-1)[keep]==truth[keep]+1).mean()))
    return out

def main():
    x,m,u,y,meta=dataset();ids=meta[:,1]==2
    print("dataset",len(meta),flush=True)
    weights={};reports={};training={};chosen={};preds={}
    for mode,field in zip(FAMILIES,(m,np.zeros_like(m),u)):
        combined=np.concatenate((x,field,field[:,::-1]),axis=-1)
        net,losses=train_head(combined,y,meta)
        training[mode]=losses
        for layer in (0,2,4):
            weights[f"{mode}_{layer}w"]=net[layer].weight.detach().numpy()
            weights[f"{mode}_{layer}b"]=net[layer].bias.detach().numpy()
        p=predict(net,combined[ids]);reports[mode]=report(p,y[ids],meta[ids]);preds[mode]=p
        print(mode,"F/R choice",[(reports[mode][s+"/choice"]["correct"],reports[mode][s+"/choice"]["states"]) for s in "FR"],flush=True)
        if mode=="connected":
            # Freeze the fitted head while cyclically moving the edge messages among legal first directions.
            local=x[ids];rewired=m[ids].copy()
            for i,label in enumerate(y[ids]):
                a=np.flatnonzero(label[0]!=-9)
                rewired[i,:,a,:]=rewired[i,:,np.roll(a,1),:]
            broken=np.concatenate((local,rewired,rewired[:,::-1]),axis=-1)
            p2=predict(net,broken);reports["rotated-messages"]=report(p2,y[ids],meta[ids]);preds["rotated-messages"]=p2
    np.savez_compressed(HERE/"weights.npz",**weights)
    yy=y[ids];testmeta=meta[ids];pairs={}
    for alternate in ("disconnected","uniform","rotated-messages"):
        for t in range(2):
            valid=(yy[:,t]!=-9);sel=(yy[:,t]==1).any(axis=1)&(valid.sum(axis=1)>1)
            def pick(which):
                p=preds[which][:,t];return np.where(valid,p[:,:,2]-.05*p[:,:,0],-99).argmax(axis=1)
            a,b=pick("connected"),pick(alternate);index=np.arange(len(a))
            ha=yy[index,t,a]==1;hb=yy[index,t,b]==1;delta=ha.astype(int)-hb.astype(int)
            bymap=[delta[sel&(testmeta[:,0]==i)].sum() for i in np.unique(testmeta[sel,0])]
            pairs[alternate+"/"+"FR"[t]]=dict(choices=int(sel.sum()),different=int((sel&(a!=b)).sum()),
                gains=int((sel&ha&~hb).sum()),losses=int((sel&~ha&hb).sum()),maps=len(bymap),
                map_positive=sum(int(z>0) for z in bymap),map_negative=sum(int(z<0) for z in bymap))
    np.savez_compressed(HERE/"direction-test.npz",y=yy,meta=testmeta,**preds)
    counts={s:dict(geometries=len(np.unique(meta[meta[:,1]==j,0])),states=int((meta[:,1]==j).sum()),
          legal_action_targets=int((y[meta[:,1]==j]!=-9).sum())) for j,s in enumerate(("train","valid","test"))}
    write(HERE/"direction.json",dict(splits=counts,metrics=reports,pairs=pairs,validation=training,features=x.shape[-1],
         weight_sha=sha(HERE/"weights.npz"),predictions=sha(HERE/"direction-test.npz")))
if __name__=="__main__":main()
