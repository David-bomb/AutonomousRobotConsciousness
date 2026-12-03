"""Learn one shared action-risk calibration and evaluate on reserved whole maps."""
import json
import numpy as np
from prepare_wave3 import HERE,SURVEY,encode,put,digest


def load():
    groups=[[],[]]
    for i in range(1600):
        with np.load(SURVEY/"mixed-budget-data"/f"{i:05}.npz") as d:
            if len(d["own"]):groups[int(i%7==0)].append(tuple(d[n] for n in ("x","y","legal","own")))
    return [tuple(np.concatenate(column) for column in zip(*part)) for part in groups]


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-32,32)))


def train(features,y):
    mean=features.mean(0);scale=features.std(0).clip(.05)
    x=np.column_stack([((features-mean)/scale).clip(-8,8),np.ones(len(y))]).astype(float)
    y=y.astype(float);coef=np.zeros(x.shape[1])
    penalty=np.full(len(coef),.0075);penalty[-1]=0
    for _ in range(60):
        p=sigmoid(x@coef)
        grad=x.T@(p-y)/len(y)+coef*penalty
        hessian=(x.T*(p*(1-p)))@x/len(y)+np.diag(penalty+1e-7)
        step=np.linalg.solve(hessian,grad)
        coef-=step/max(1.,np.abs(step).max()/2)
        if np.abs(step).max()<1e-8:break
    return coef,mean,scale


def main():
    (x,y,m,oo),(hx,hy,hm,ho)=load();coef,center,scale=train(x[m],y[m])
    path=SURVEY/"mixed-budget-weights.npz"
    if path.exists():
        with np.load(path) as old:
            for k,v in (("coef",coef),("center",center),("scale",scale)):assert np.allclose(old[k],v,atol=1e-12,rtol=1e-12)
    else:np.savez(path,coef=coef,center=center,scale=scale)
    probs=sigmoid(((hx-center)/scale).clip(-8,8)@coef[:-1]+coef[-1])
    # Feature columns 24 and 25 are the two declared mixtures of raw world votes.
    report={}
    for name,values in (("raw",hx[:,:,24]),("with_origin",hx[:,:,25]),("learned",probs)):
        scores=np.where(hm,values,np.inf);best=scores.min(1)
        i=np.arange(len(ho));chosen=scores.argmin(1)
        chosen=np.where(scores[i,ho]<=best+.025,ho,chosen)
        before=hy[i,ho];after=hy[i,chosen]
        report[name]=dict(brier=float(((values[hm]-hy[hm])**2).mean()),parent_fail=int(before.sum()),selected_fail=int(after.sum()),
                          avoided=int((before&~after).sum()),new=int((~before&after).sum()))
    out=dict(training_states=len(oo),validation_states=len(ho),train_actions=int(m.sum()),validation_actions=int(hm.sum()),
             reserved_geometries=len(range(0,1600,7)),metrics=report,weights=digest(path),plan=digest(HERE/"mixed-budget-plan.json"))
    put(SURVEY/"mixed-budget-fit.json",encode(out));print(out,flush=True)


if __name__=="__main__":main()
