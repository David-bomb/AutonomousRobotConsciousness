"""Small geometry-bagged regression trees and ridge predicting terminal rescue and loss."""
import numpy as np

def extend(raw,keys):
    x=np.atleast_2d(np.asarray(raw,dtype=float))
    col=lambda k:x[:,keys.index(k)]
    first_f=1/(1+np.exp(-np.clip((col("stock-sign")-26)/4,-15,15)))
    pressure=1/(1+np.exp(np.clip(col("fuel-slack")/4,-15,15)))
    rf=col("F0-gain")*first_f+col("R0-gain")*(1-first_f)
    gains=(col("path-0-diff"),col("path-1-diff"))
    return np.column_stack((x,first_f,rf,first_f*col("source-1-gap"),first_f*col("source-2-gap"),
        pressure,pressure*gains[0],(1-pressure)*gains[1],first_f*gains[0]+(1-first_f)*gains[1]))

def ridge(x,y,w,lmbd):
    x=np.column_stack((np.ones(len(x)),x));w=w/w.mean()
    return np.linalg.solve((x.T*w)@x+lmbd*np.eye(x.shape[1]),(x.T*w)@y)

def grow(x,y,w,geo,rng,depth):
    total=w.sum()
    mean=(w@y+.30*np.array([.08,.12]))/(total+.30)
    leaf=[float(v) for v in mean]
    if depth==0 or len(np.unique(geo))<10 or len(y)<16:return leaf
    best=None
    for j in rng.choice(x.shape[1],size=min(18,x.shape[1]),replace=False):
        lo,hi=np.quantile(x[:,j],[.08,.92])
        if hi-lo<1e-7:continue
        cuts=np.unique(np.quantile(x[:,j],rng.uniform(.13,.87,3)))
        for c in cuts:
            left=x[:,j]<=c
            lw=w[left].sum();rw=total-lw
            if min(lw,rw)<1.8 or min(left.sum(),(~left).sum())<5:continue
            if min(len(set(geo[left])),len(set(geo[~left])))<4:continue
            lv=w[left]@y[left]/lw;rv=w[~left]@y[~left]/rw
            score=lw*rw/total*(np.square(lv-rv).sum()+.65*((lv[0]-lv[1])-(rv[0]-rv[1]))**2)
            if best is None or score>best[0]:best=(score,int(j),float(c),left)
    if best is None or best[0]<1e-7:return leaf
    _,j,c,left=best
    return [j,c,grow(x[left],y[left],w[left],geo[left],rng,depth-1),
            grow(x[~left],y[~left],w[~left],geo[~left],rng,depth-1)]

def train(raw,y,weight,geos,keys,seed):
    x=extend(raw,keys);center=np.median(x,axis=0);scale=np.maximum(.18,x.std(0))
    scaled=np.clip((x-center)/scale,-3,3)
    y=np.asarray(y);w=np.asarray(weight)*(1+1.5*np.sum(y,axis=1))
    # One geometry has approximately one unit of weight before sparse-contrast weighting.
    reg=ridge(scaled,y,w,max(15.,.15*len(set(geos))))
    unique,ids=np.unique(geos,return_inverse=True);rng=np.random.default_rng(seed)
    trees=[]
    for _ in range(28):
        bag=rng.choice(len(unique),size=len(unique),replace=True)
        multiplicity=np.bincount(bag,minlength=len(unique))[ids]
        use=multiplicity>0
        trees.append(grow(scaled[use],y[use],w[use]*multiplicity[use],ids[use],rng,3))
    return dict(center=center.tolist(),scale=scale.tolist(),ridge=reg.tolist(),forest=trees)

def predict(raw,keys,model):
    x=extend(raw,keys)[0];x=np.clip((x-model["center"])/model["scale"],-3,3)
    linear=np.clip(np.r_[1.,x]@model["ridge"],0,1)
    forest=np.zeros(2)
    for node in model["forest"]:
        while len(node)==4:
            j,c,left,right=node
            node=left if x[j]<=c else right
        forest+=node
    return np.stack((linear,forest/len(model["forest"])))

def fit_neighbors(records,keys):
    names=["fuel-slack","repair-slack","stock-sign","degree","direction-agreement","goal-gain",
        "source-0-gap","source-1-gap","source-2-gap","F0-gain","R0-gain","F1-gain","R1-gain",
        "path-0-diff","path-1-diff","space-0-diff","space-1-diff","first-head-0-diff"]
    idx=[keys.index(k) for k in names];x=[];y=[];weights=[]
    for r in records:
        if not r["budgets"]:continue
        budgets=r["budgets"];native=budgets[0];b=str(native["base"])
        density=np.exp([-abs(t["delta"][0])/2.5-abs(t["delta"][1])/1.35 for t in budgets])
        density/=density.sum()
        for a,vec in native["features"].items():
            if a==b:continue
            ret=np.array([int(t["trips"][a]["outcome"]=="SUCCESS")-int(t["trips"][b]["outcome"]=="SUCCESS") for t in budgets])
            x.append(np.asarray(vec)[idx]);y.append([density@(ret>0),density@(ret<0)])
            weights.append(1./(len(native["features"])-1))
    x=np.asarray(x);mu=np.median(x,axis=0);sd=np.maximum(.2,x.std(0))
    return dict(idx=idx,mu=mu.tolist(),sd=sd.tolist(),x=np.round(np.clip((x-mu)/sd,-3,3),5).tolist(),
                y=np.round(y,7).tolist(),w=weights)

def neighbor_prediction(raw,model):
    q=np.clip((np.asarray(raw)[model["idx"]]-model["mu"])/model["sd"],-3,3)
    dist=np.mean(np.square(np.asarray(model["x"])-q),axis=1)
    rank=np.argsort(dist,kind="stable");target=np.asarray(model["y"]);w=np.asarray(model["w"]);out=[]
    for k in (9,25):
        sel=rank[:k];local=np.exp(-dist[sel]/max(.15,float(dist[sel][-1])))*w[sel]
        out.append((local@target[sel]+.25*np.array([.03,.08]))/(local.sum()+.25))
    return np.array(out)
