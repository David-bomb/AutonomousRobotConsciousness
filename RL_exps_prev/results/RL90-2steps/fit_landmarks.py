"""Fit one coarse geometric decision split by verified paired out-of-fold physical finishes."""
from hashlib import sha256
import json
import numpy as np

from prepare_wave3 import HERE,SURVEY,digest,encode,put


def leaf(wins):
    total=wins.sum(0)
    best=int(total.argmax())
    return best if total[best]>=total[0]+3 else 0


def fit(x,y,feature,quantile):
    if feature is None:
        return dict(feature=None,expert=leaf(y))
    threshold=float(np.quantile(x[:,feature],quantile))
    low=x[:,feature]<=threshold
    if min(low.sum(),(~low).sum())<60:
        return None
    return dict(feature=feature,threshold=threshold,above=leaf(y[~low]),below=leaf(y[low]))


def choose(x,rule):
    if rule["feature"] is None:
        return np.full(len(x),rule["expert"],np.int32)
    return np.where(x[:,rule["feature"]]<=rule["threshold"],rule["below"],rule["above"])


def main():
    rows=json.loads((HERE/"landmark-training/fit.json").read_bytes())
    assert len(rows)==len({r["geometry"] for r in rows})==300
    x=np.asarray([r["features"] for r in rows])
    y=np.asarray([r["wins"] for r in rows])
    order=sorted(range(len(rows)),key=lambda i:sha256(("landmark-cv2:"+rows[i]["geometry"]).encode()).digest())
    folds=np.empty(len(rows),np.int32)
    folds[order]=np.arange(len(rows))%5
    candidates=[(None,None)]+[(j,p) for j in range(x.shape[1]) for p in (.25,.5,.75)]
    accepted=[]
    for j,(f,p) in enumerate(candidates):
        row=fit(x,y,f,p)
        if row is None:
            continue
        runs=[]
        for fold in range(5):
            ix=folds==fold
            subset=fit(x[~ix],y[~ix],f,p)
            if subset is None:
                break
            picked=choose(x[ix],subset)
            runs.append(int(y[ix][np.arange(ix.sum()),picked].sum()))
        if len(runs)==5:
            accepted.append((sum(runs),f is None,-j,dict(feature=f,quantile=p,cv=runs,rule=row)))
    best=max(accepted,key=lambda row:row[:3])[-1]
    idx=choose(x,best["rule"])
    report=dict(rule=best["rule"],cv=best["cv"],fitted_success=int(y[np.arange(len(y)),idx].sum()),
        fit_wave4=int(y[:,0].sum()),constant_totals=y.sum(0).tolist(),alternatives=[r[-1] for r in accepted],
        rule_registration=digest(HERE/"landmark-plan.json"),source=digest(SURVEY/"landmark_experts.py"),
        fit_sha256=digest(HERE/"landmark-training/fit.json"))
    put(HERE/"landmark-frozen.json",encode(report))
    print(best,report["constant_totals"],flush=True)


if __name__=="__main__":main()
