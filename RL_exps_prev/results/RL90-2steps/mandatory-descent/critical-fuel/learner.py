from functools import lru_cache
import sys
import numpy as np
try:
    from .common import HERE,read,write,sha
    from .features import build
    from .domain import core,exact,best
except ImportError:
    from common import HERE,read,write,sha
    from features import build
    from domain import core,exact,best
def merge(indices):
    arrs=[]
    for i in indices:
        with np.load(HERE/f"features-{i}.npz") as f:arrs.append({k:f[k] for k in f.files})
    return {k:(arrs[0][k] if k=="named" else np.concatenate([a[k] for a in arrs])) for k in arrs[0]}
def logit(p):
    p=np.clip(p,.0001,.9999);return np.log(p/(1-p))
def fit(d,mode):
    import torch
    torch.set_num_threads(1);torch.manual_seed(354201);torch.use_deterministic_algorithms(True)
    good=d["leg"].copy();reverse=d["reverse"];good[np.where(reverse>=0)[0],reverse[reverse>=0]]=False
    if mode=="native":good&=d["native"][:,None]
    ids,actions=np.nonzero(good);ix=[j for j in range(d["x"].shape[-1]) if mode!="no_named" or j not in d["named"]]
    xx=d["x"][ids,actions][:,ix];yy=d["y"][ids,actions].astype(np.float32);base=logit(d["gp"][ids,actions]).astype(np.float32)
    _,g=np.unique(d["geo"],return_inverse=True);rows=good.any(1);ng=np.bincount(g[rows],minlength=g.max()+1)
    weight=1/(ng[g[ids]]*good.sum(1)[ids]);weight/=weight.sum()
    mean=np.average(xx,axis=0,weights=weight);sd=np.sqrt(np.average((xx-mean)**2,axis=0,weights=weight));sd[sd<1e-5]=1.
    x=torch.from_numpy(np.clip((xx-mean)/sd,-6,6).astype(np.float32));y=torch.from_numpy(yy);g0=torch.from_numpy(base);w=torch.from_numpy(weight.astype(np.float32))
    mlp=torch.nn.Sequential(torch.nn.Linear(len(ix),32),torch.nn.Tanh(),torch.nn.Linear(32,1))
    torch.nn.init.zeros_(mlp[2].weight);torch.nn.init.zeros_(mlp[2].bias)
    optim=torch.optim.AdamW(mlp.parameters(),lr=.012,weight_decay=.015);curve=[]
    for epoch in range(80):
        dl=3*torch.tanh(mlp(x).squeeze(1));loss=(w*torch.nn.functional.binary_cross_entropy_with_logits(g0+dl,y,reduction="none")).sum()
        optim.zero_grad();loss.backward();optim.step()
        if epoch in (0,9,39,79):curve.append([epoch+1,float(loss.detach())])
    return dict(ix=ix,mean=mean.tolist(),sd=sd.tolist(),w1=mlp[0].weight.detach().numpy().T.tolist(),b1=mlp[0].bias.detach().numpy().tolist(),
        w2=mlp[2].weight.detach().numpy().ravel().tolist(),b2=float(mlp[2].bias.detach()[0]),alpha=1.,curve=curve,training_geo=int((ng>0).sum()),training_actions=len(ids))
def residual(x,head):
    x=np.clip((np.asarray(x)[...,head["ix"]]-head["mean"])/head["sd"],-6,6)
    return 3*np.tanh(np.tanh(x@np.asarray(head["w1"])+head["b1"])@np.asarray(head["w2"])+head["b2"])
def calculate(x,gp,head):return 1/(1+np.exp(-np.clip(logit(gp)+head["alpha"]*residual(x,head),-45,45)))
def prediction(v,old,head):
    x,gp,mask,leg,r,q,_,_=build(v,old)
    return exact(v,old,calculate(x,gp,head),r)
def choose(v,old,p,threshold):
    gp,permit,leg,rev,q,*_=core(v,old);own=int(q.argmax());a=best(q,p,permit)
    return a if p[a]>=.60 and p[a]-p[own]>threshold else own
def train(pre):
    data=merge(range(201,217 if pre else 229));modes=["full"] if pre else ["full","native","no_named"]
    heads={m:fit(data,m) for m in modes};p=HERE/("preliminary.json" if pre else "uncalibrated.json")
    write(p,heads["full"] if pre else heads);print("fit",pre,{k:(v["training_geo"],v["training_actions"],v["curve"]) for k,v in heads.items()},flush=True)
def estimates(d,h=None):
    p=d["gp"].copy() if h is None else calculate(d["x"],d["gp"],h)
    i=np.flatnonzero(d["reverse"]>=0);p[i,d["reverse"][i]]=d["reverse_label"][i]
    return p
def stats(d,p,threshold=.15):
    err=((p-d["y"])**2*d["leg"]).sum(1)/d["leg"].sum(1)
    gs=np.unique(d["geo"]);by={x:err[d["geo"]==x].mean() for x in gs};own=d["own"];ii=np.arange(len(own))
    top=np.array([best(q,pp,m) for q,pp,m in zip(d["q"],p,d["mask"])]);swap=(top!=own)&(p[ii,top]>=.6)&(p[ii,top]-p[ii,own]>threshold);adopt=np.where(swap,top,own)
    direct=d["y"][ii,top];base=d["y"][ii,own];sel=d["y"][ii,adopt]
    return dict(geometries=len(by),states=len(own),brier=float(np.mean(list(by.values()))),top_correct=int(direct.sum()),w9_correct=int(base.sum()),
        w9_error_geometries=len(set(d["geo"][~base])),top_error_geometries=len(set(d["geo"][~direct])),accepted=int(swap.sum()),accepted_wrong=int((swap&~sel).sum()),
        corrected=int((~base&sel).sum()),spoiled=int((base&~sel).sum()),corrected_geometries=len(set(d["geo"][~base&sel])),spoiled_geometries=len(set(d["geo"][base&~sel])))
def calibrate():
    d=merge(range(229,233));trainset=merge(range(201,229));heads=read(HERE/"uncalibrated.json");curves={};reports={}
    for k,h in heads.items():
        curve={}
        for alpha in (.5,.75,1):
            h["alpha"]=alpha;curve[str(alpha)]=stats(d,estimates(d,h))
        alpha=min((.5,.75,1),key=lambda a:(curve[str(a)]["brier"],a));h["alpha"]=alpha;curves[k]=curve;reports[k]=curve[str(alpha)]
    reports["grammar"]=stats(d,estimates(d));tr=stats(trainset,estimates(trainset));ok=(tr["geometries"]>=80 and tr["w9_error_geometries"]>=10 and tr["top_error_geometries"]>=5 and reports["grammar"]["geometries"]>=25)
    write(HERE/"calibration.json",dict(methods=reports,curves=curves,training=tr,eligible=bool(ok),threshold_for_state_diagnostics=.15))
    write(HERE/"heads.json",dict(heads=heads,eligible=bool(ok),calibration=sha(HERE/"calibration.json"),plan=sha(HERE/"plan.md")))
    print("calibration",ok,reports,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="calibrate":calibrate()
    else:train(sys.argv[1]=="pre")
