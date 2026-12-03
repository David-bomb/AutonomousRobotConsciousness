"""Fit outcome-maximizing trees on paired complete rides, with a disjoint leaf calibration."""
import json
from collections import Counter
import numpy as np
from landmark_router import HERE,choose


def best(y,charge):
    delta=y-y[:,[0]]
    adjusted=delta.sum(0)-charge*np.sqrt((delta!=0).sum(0))
    k=int(adjusted.argmax())
    return k,float(adjusted[k])


def grow(x,y,depth,minimum):
    k,utility=best(y,1.)
    fallback=dict(expert=k)
    if not depth or len(x)<2*minimum:return fallback
    split=None;best_score=utility+1.
    for j,column in enumerate(x.T):
        for boundary in np.unique(column)[:-1]:
            left=column<=boundary
            if min(left.sum(),(~left).sum())<minimum:continue
            score=best(y[left],1.)[1]+best(y[~left],1.)[1]
            if score>best_score:
                split=(j,int(boundary),left);best_score=score
    if split is None:return fallback
    j,b,left=split
    return dict(feature=j,threshold=b,left=grow(x[left],y[left],depth-1,minimum),
                right=grow(x[~left],y[~left],depth-1,minimum))


def calibrate(x,y,tree):
    if "expert" in tree:
        k=tree["expert"]
        delta=y[:,k]-y[:,0]
        if delta.sum()<=.50*np.sqrt((delta!=0).sum()):tree["expert"]=0
        return
    left=x[:,tree["feature"]]<=tree["threshold"]
    calibrate(x[left],y[left],tree["left"])
    calibrate(x[~left],y[~left],tree["right"])


def report(x,y,menu):
    own=y[:,0]
    out=[]
    for rule in menu:
        ids=np.array([choose(row,rule) for row in x]);res=y[np.arange(len(x)),ids]
        out.append(dict(success=int(res.sum()),gain=int((res>own).sum()),loss=int((res<own).sum()),
                        selection={int(k):int(v) for k,v in Counter(ids).items()}))
    return out


def main():
    raw=[json.loads((HERE/"router-trips"/f"{i:05}.json").read_bytes()) for i in range(1600)]
    x=np.array([r["features"] for r in raw]);y=np.array([[v=="SUCCESS" for v in r["arms"]] for r in raw]).astype(int)
    index=np.arange(len(x));hold=index%7==0;train=~hold & (index%3!=0);honest=~hold & ~train
    menus=[]
    for depth in (1,2,3):
        for minimum in (60,100,160):
            rule=grow(x[train],y[train],depth,minimum)
            calibrate(x[honest],y[honest],rule);menus.append(rule)
    menus.extend([dict(expert=k) for k in (1,2,5)])
    def physical(g):
        return dict(n=int(g.sum()),individual=y[g].sum(0).tolist(),oracle=int(y[g].max(1).sum()),rules=report(x[g],y[g],menus))
    record=dict(menus=menus,training=physical(train),calibration=physical(honest),validation=physical(hold))
    (HERE/"landmark-router-trees.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print({k:(v["n"],v["individual"],v["oracle"]) for k,v in record.items() if k!="menus"},flush=True)


if __name__=="__main__":main()
