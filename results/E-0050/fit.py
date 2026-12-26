"""Fit all three conditional quantities on T01 and score frozen orderings."""
import json
from common import RUNS,start,write,append,sha,initialise,pack,gpu,gpu_report
from frontier import select
from policy_impl import estimates
import numpy as np
import torch
from torch.nn import functional as F


def read_group(subset,receipt):
    root=RUNS/"FR01D"
    x=root/(subset+"-public.npz");y=root/(subset+"-teacher.npz")
    assert sha(x)==receipt["xsha"] and sha(y)==receipt["ysha"]
    with np.load(x) as xx,np.load(y) as yy:
        data={k:xx[k] for k in xx.files};data.update({k:yy[k] for k in yy.files})
    return data


def flatten(b):
    valid=np.arange(4)[None,:]<b["n"][:,None]
    return b["x"][valid],b["labels"][valid].astype(np.float32),np.broadcast_to(b["m"][:,None],valid.shape)[valid]


def losses(model,x,y):
    output=model(x)
    truth=y[:,0]
    binary=F.binary_cross_entropy_with_logits(output[:,0],truth)
    pred=F.softplus(output[:,1:])
    loss=(pred-y[:,1:]/pred.new_tensor([20.,64.])).square()
    parts=torch.stack((truth,1-truth),dim=-1)
    return binary+(loss*parts).sum(0).div(parts.sum(0).clamp(min=1)).sum()


def price(n,dist,p,s,e,y,penalty,recursive):
    get=select(dist,p,s,e,penalty,recursive)
    mask=(1<<n)-1;origin=n;spent=0.;order=[]
    while mask:
        _,i=get(origin,mask)
        order.append(int(i));spent+=dist[origin,i]
        if y[i,0]:
            return float(spent+y[i,1]),order
        spent+=y[i,2]
        origin=i;mask^=1<<i
    return float(spent+penalty),order


def held(model,b,base_p,nmaps,out):
    fx,fy,fm=flatten(b)
    p,s,e=estimates(model,fx)
    pred=np.column_stack((p,s,e));pos=0
    def mapmean(z,m):
        return float(np.mean([z[m==i].mean() for i in np.unique(m)])) if len(z) else None
    good=fy[:,0]==1
    summary=dict(brier=mapmean((p-fy[:,0])**2,fm),constant_brier=mapmean((base_p-fy[:,0])**2,fm),
                 mae_success=mapmean(abs(s[good]-fy[good,1]),fm[good]),mae_failure=mapmean(abs(e[~good]-fy[~good,2]),fm[~good]),
                 groups=len(p),fit_rate=base_p)
    deltas=[];maps=[];shared=[];changed=0;first_move_changed=actual_changed=0;pairs_total=pairs_shared=0
    for row,n_ in enumerate(b["n"]):
        n=int(n_)
        pr=pred[pos:pos+n].T;pos+=n
        if not b["active"][row]:
            continue
        dist=np.vstack((b["dist"][row,:n,:n],b["dist"][row,4,:n]))
        truth=b["labels"][row,:n]
        penalty=float(b["penalty"][row])
        vals=[price(n,dist,*pr,truth,penalty,recursive=mode) for mode in (False,True)]
        pair_overlap=b["overlap"][row,:n,:n][np.triu_indices(n,1)]>0
        pairs_total+=len(pair_overlap);pairs_shared+=int(pair_overlap.sum())
        sh=bool(pair_overlap.any())
        diff=vals[1][0]-vals[0][0]
        changed+=vals[0][1][0]!=vals[1][1][0]
        choices=[v[1][0] for v in vals]
        first=[int(b["first"][row,i]) for i in choices]
        physical=[a if -.55+1.3*pr[0,i]>0 else int(b["base"][row]) for a,i in zip(first,choices)]
        first_move_changed+=first[0]!=first[1]
        actual_changed+=physical[0]!=physical[1]
        deltas.append(diff);maps.append(int(b["m"][row]));shared.append(sh)
        append(out/"held-orders.jsonl",dict(row=row,map=maps[-1],step=int(b["t"][row]),overlap=sh,
                          myopic=vals[0],recursive=vals[1],first=first,physical=physical,delta=diff))
    assert pos==len(fx)
    d=np.array(deltas);m=np.array(maps);mask=np.array(shared,dtype=bool)
    bymap=[float(d[m==i].mean()) if (m==i).any() else 0. for i in range(nmaps)]
    summary.update(active_views=len(d),active_maps=len(set(maps)),all_maps=nmaps,delta_all_maps=float(np.mean(bymap)),
                   delta_active=mapmean(d,m),delta_overlap=mapmean(d[mask],m[mask]),delta_disjoint=mapmean(d[~mask],m[~mask]),
                   pairs_total=pairs_total,pairs_overlap=pairs_shared,views_overlap=int(mask.sum()),first_group_changed=int(changed),
                   first_proposal_changed=int(first_move_changed),physical_changed=int(actual_changed))
    np.savez_compressed(out/"held-predictions.npz",pred=pred,map=fm,truth=fy,delta_by_map=bymap)
    return summary


def main():
    source=RUNS/"FR01D"
    receipt=json.loads((source/"result.json").read_bytes())
    out=start("FR01PT",dict(data=sha(source/"result.json"),seed=50002,epochs=16,batch=128,lr=.002))
    net=initialise(50002)
    pack(out/"base.pt",net,"base");pack(out/"uniform.pt",net,"uniform")
    xf,yf,_=flatten(read_group("fit",receipt["fit"]))
    xt,yt,_=flatten(read_group("tune",receipt["tune"]))
    device=gpu();model=net.geometry.to(device)
    x=torch.from_numpy(xf).to(device); y=torch.from_numpy(yf).to(device)
    tx=torch.from_numpy(xt).to(device);ty=torch.from_numpy(yt).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    rng=np.random.default_rng(50002);best=float("inf")
    for epoch in range(1,17):
        order=rng.permutation(len(x))
        for start_at in range(0,len(order),128):
            ids=torch.as_tensor(order[start_at:start_at+128],device=device)
            pilot=epoch==1 and start_at==0
            if pilot:
                old=[p.detach().clone() for p in model.parameters()]
                old_pred=model(x[ids]).detach().clone()
            loss=losses(model,x[ids],y[ids])
            opt.zero_grad();loss.backward();opt.step()
            if pilot:
                with torch.no_grad():
                    delta=max(float((p-q).abs().max()) for p,q in zip(model.parameters(),old))
                    dp=float((model(x[ids])[:,0].sigmoid()-old_pred[:,0].sigmoid()).abs().max())
                assert delta>0 and dp>0
                write(out/"pilot.json",dict(device=str(device),parameter=delta,probability=dp,**gpu_report()))
        with torch.no_grad():
            tune=float(losses(model,tx,ty))
        append(out/"epochs.jsonl",dict(epoch=epoch,tune=tune))
        if tune<best:
            best=tune;best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.cpu().load_state_dict(best_state)
    with torch.inference_mode():
        metrics=held(model,read_group("held",receipt["held"]),float(yf[:,0].mean()),receipt["held"]["maps"],out)
    pack(out/"myopic.pt",net,"myopic");pack(out/"recursive.pt",net,"recursive")
    result=dict(best_epoch=best_epoch,tune=best,held=metrics,**gpu_report(),weights={p.name:sha(p) for p in out.glob("*.pt")})
    write(out/"result.json",result);print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
