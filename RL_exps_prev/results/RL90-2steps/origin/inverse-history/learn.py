"""Train all ablations on matching recorded starts and publish paired offline comparisons."""
import argparse
from collections import Counter
import json
from banks import HERE,save
from model import Net,predict,action,VARIANTS
from runtime_local import np,torch
from torch.nn import functional as F
MODES=("none","old","true","inv")
def targets(ds):
    d=ds["labels"];valid=d<10**7
    return np.stack([valid,valid&(d==d.min(1)[:,None])],2).astype(np.float32)
def train(ds,mode,epochs):
    torch.manual_seed(4911287)
    rng=np.random.default_rng(4911287)
    raw=ds[mode];m=ds["mask"];t=targets(ds)
    keep=t[:,:,0].any(1);mask=torch.as_tensor(m[keep]);y=torch.from_numpy(t[keep]);x=torch.from_numpy(raw[keep])
    model=Net(x.shape[-1]);opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.004)
    for ep in range(epochs):
        if ep in (10,19):
            for g in opt.param_groups:g["lr"]*=.45
        for batch in np.array_split(rng.permutation(len(x)),max(1,len(x)//128)):
            pred=model(x[batch],mask[batch]);yy=y[batch];mm=mask[batch]
            weight=1.+2.*((yy[:,:,0].sum(1)<mm.sum(1))[:,None,None])
            loss=(F.binary_cross_entropy_with_logits(pred,yy,reduction="none")*mm[:,:,None]*weight).sum()/(mm.sum()*2)
            opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(dim=x.shape[-1],net=model.state_dict()),HERE/(mode+".pt"))
def audit(ds):
    m=ds["mask"];y=targets(ds);own=ds["own"];res={}
    for mode in MODES:
        q=np.concatenate([predict(mode,ds[mode][idx],m[idx]) for idx in np.array_split(np.arange(len(m)),max(1,len(m)//500))])
        # The ordinary representative gap is exactly the clipping used in action().
        gaps=ds["none"][:,:,1];stats={}
        for variant,(threshold,good,penalty) in VARIANTS.items():
            mix=.9 if variant=="risk" else .2 if variant=="opt" else .65
            guide=q[:,:,0]*mix+q[:,:,1]*(1-mix)
            val=guide+penalty*gaps
            b=np.where(m,val,-100).argmax(1);r=np.arange(len(m))
            edit=(val[r,b]-val[r,own]>=threshold)&(guide[r,b]>=good)
            a=np.where(edit,b,own);v=y[r,a,0];vo=y[r,own,0];o=y[r,a,1];oo=y[r,own,1]
            stats[variant]=dict(changed=int(edit.sum()),viable_plus=int((v>vo).sum()),viable_minus=int((v<vo).sum()),
                                optimal_plus=int((o>oo).sum()),optimal_minus=int((o<oo).sum()))
        labels=np.broadcast_to(m[:,:,None],y.shape)
        res[mode]=dict(brier=((q-y)**2)[labels].mean().item(),variants=stats)
    return res
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--epochs",type=int,default=24);p=a.parse_args()
    fit=np.load(HERE/"fit-features.npz");cal=np.load(HERE/"cal-features.npz")
    for mode in MODES:train(fit,mode,p.epochs)
    report=audit(cal);save(HERE/"offline-ablation.json",report);print(json.dumps(report),flush=True)
