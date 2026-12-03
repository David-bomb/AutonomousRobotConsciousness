from collections import Counter,defaultdict
import numpy as np
from common import HERE,read,write,sha
from learner import merge,estimates,stats
from domain import best
def compare(d,p,threshold):
    own=d["own"];ix=np.arange(len(own));top=np.array([best(q,row,m) for q,row,m in zip(d["q"],p,d["mask"])])
    swap=(top!=own)&(p[ix,top]>=.6)&(p[ix,top]-p[ix,own]>threshold)
    return np.where(swap,top,own),top

def reliability(d,p):
    # Exclude exact return moves to show calibration where the answer was not already public.
    take=d["leg"].copy();ids=np.flatnonzero(d["reverse"]>=0);take[ids,d["reverse"][ids]]=False
    i,a=np.nonzero(take);pred=p[i,a];true=d["y"][i,a].astype(float)
    _,g=np.unique(d["geo"],return_inverse=True);counts=np.bincount(g[take.any(1)],minlength=g.max()+1)
    w=1/(counts[g[i]]*take.sum(1)[i]);w/=w.sum();bins=[]
    which=np.searchsorted(np.arange(1,10)/10,pred,side="right")
    for j in range(10):
        mask=which==j
        if mask.any():bins.append(dict(lo=j/10,actions=int(mask.sum()),geometries=len(set(d["geo"][i[mask]])),
            mass=float(w[mask].sum()),mean_prediction=float(np.average(pred[mask],weights=w[mask])),fraction_descent=float(np.average(true[mask],weights=w[mask]))))
    return dict(brier=float(np.average((pred-true)**2,weights=w)),bins=bins,actions=len(pred))
def table(d,heads,threshold):
    ps={"grammar":estimates(d),**{k:estimates(d,h) for k,h in heads.items()}};actions={k:compare(d,p,threshold)[0] for k,p in ps.items()};actions["w9"]=d["own"]
    info={}
    for left in ("full","native","no_named","grammar"):
        for right in ("w9","grammar","native","no_named"):
            if left==right:continue
            count=Counter();cases=[];seen=set();first=Counter();delta=Counter()
            for q,(a,b) in enumerate(zip(actions[left],actions[right])):
                if a==b:continue
                geom=d["geo"][q].decode();y=d["y"][q];good=int(y[a])-int(y[b]);count["changes"]+=1;count["gain"]+=good>0;count["loss"]+=good<0
                delta[geom]+=good
                if geom not in seen:
                    first["changes"]+=1;first["gain"]+=good>0;first["loss"]+=good<0;seen.add(geom)
                    cases.append(dict(geometry=geom,key=d["key"][q].decode(),left=int(a),right=int(b),gain=good))
            info[left+"|"+right]=dict(stages=count,first_on_map=first,cases=cases)
    # Geometry-level Brier differences use paired resampling of complete geometries.
    gs=np.unique(d["geo"]);errs={}
    for k,p in ps.items():
        loss=((p-d["y"])**2*d["leg"]).sum(1)/d["leg"].sum(1)
        errs[k]=np.array([loss[d["geo"]==g].mean() for g in gs])
    diffs={};rng=np.random.default_rng(893354229)
    for k in ("grammar","native","no_named"):
        dlt=errs[k]-errs["full"];sample=rng.choice(dlt,(4000,len(gs)),replace=True).mean(1)
        diffs[k]=dict(improvement=float(dlt.mean()),ci95=np.quantile(sample,[.025,.975]).tolist())
    return dict(pairs=info,paired_brier=diffs,threshold=threshold)
def main():
    d=merge(range(229,233));hc=read(HERE/"heads.json");heads=hc["heads"];th=read(HERE/"choice.json")["threshold"] if (HERE/"choice.json").exists() else .15
    # Distinguish spectra of public states and first encounters on actual W9.
    masks={"all":np.ones(len(d["own"]),bool),"native_W9":d["native"],"only_after_learner":~d["native"],
        "named_single_F":d["x"][:,0,d["named"][0]]>.5,"multiple_named_F":d["x"][:,0,d["named"][0]]<.5}
    groups={}
    for name,q in masks.items():
        if not q.any():continue
        ds={k:a[q] if k!="named" else a for k,a in d.items()}
        groups[name]={k:stats(ds,estimates(ds,h),th) for k,h in {"grammar":None,**heads}.items()}
    out=dict(all=table(d,heads,th),groups=groups,reliability_unknown_moves={k:reliability(d,estimates(d,h)) for k,h in {"grammar":None,**heads}.items()},
        first_on_map_order="W9 prefix in time order, followed by novel observations on the preliminary learner prefix",calibration_input=sha(HERE/"calibration.json"))
    write(HERE/"action-analysis.json",out);print("conditional action analysis",groups["all"],flush=True)
if __name__=="__main__":main()
