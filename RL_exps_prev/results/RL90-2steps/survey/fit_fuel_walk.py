"""Calibrate public path masses against measured nearest-F directions, split by source maze."""
import json
import numpy as np
from fuel_walk_policy import HERE


def read():
    splits=[[],[]];keys=("features","mask","down","own","slack")
    for i in range(2400):
        with np.load(HERE/"fuel-walk-data"/f"{i:05}.npz") as d:
            if len(d["own"]):splits[int(i%7==0)].append(tuple(d[k] for k in keys))
    return [tuple(np.concatenate(v) for v in zip(*rows)) for rows in splits]


def fit_dataset(fit,val,weights_path,report_path):
    x,mask,y,own,slack=fit
    valid=mask|y
    mean=x[valid].mean(0);scale=x[valid].std(0).clip(.10,None)
    z=np.clip((x[valid]-mean)/scale,-8,8).astype(float)
    z=np.column_stack((z,np.ones(len(z))));target=y[valid]
    w=(np.where(slack<=1,2.,1.)/valid.sum(1))[:,None]*np.ones_like(y)
    w=w[valid];coef=np.zeros(z.shape[1])
    reg=np.eye(len(coef))*.001*w.sum();reg[-1,-1]=0.
    for _ in range(24):
        p=1/(1+np.exp(-np.clip(z@coef,-30,30)))
        g=z.T@(w*(p-target))+reg@coef
        h=z.T@((w*p*(1-p))[:,None]*z)+reg
        increment=np.linalg.solve(h,g)
        coef-=increment
        if np.max(np.abs(increment))<1e-7:break
    np.savez(weights_path,coef=coef,mean=mean,scale=scale)
    report={}
    for name,(x,m,y,own,s) in zip(("training","held_geometry"),(fit,val)):
        allowed=m|y
        z=np.clip((x-mean)/scale,-8,8)@coef[:-1]+coef[-1]
        selected=np.where(allowed & (x[:,:,0]>0),z,-1e8).argmax(1)
        assert not np.any(y & (x[:,:,0]==0))
        ix=np.arange(len(own));report[name]={}
        for tag,subset in (("all",s>=0),("tight",s<=1)):
            ref=y[ix,own][subset];new=y[ix,selected][subset]
            report[name][tag]=dict(states=int(subset.sum()),baseline=int(ref.sum()),rank=int(new.sum()),
                                    gained=int((~ref&new).sum()),lost=int((ref&~new).sum()))
    report_path.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report,flush=True)


if __name__=="__main__":fit_dataset(*read(),HERE/"fuel-walk-rank.npz",HERE/"fuel-walk-fit.json")
