"""Fit action-return differences only from common-wave9 terminal continuations."""
from collections import Counter
from argparse import ArgumentParser
import hashlib
import json
from banks import HERE,write,rows
from sources import np
import origin

def samples(files):
    xx=[];yy=[];ss=[];ww=[];geos=[];groups=[];drivers=Counter();contrasts=Counter();maps=set();shape=Counter()
    cases=[];total_examples=0;branches=0;has_branch=0
    for path in files:
        r=json.loads(path.read_bytes())
        drivers[str(r["driver"])]+=1
        ex=r["examples"];total_examples+=len(ex);has_branch+=bool(ex)
        for event in ex:
            votes=event["votes"];base=event["branches"][str(votes[0])]
            outs=event["branches"]
            branches+=len(outs)
            shape["three" if len(set(votes))==3 else "both override" if votes[1]==votes[2] else
                  "opening" if votes[1]!=votes[0] else "margin"]+=1
            for key,v in event["alternatives"].items():
                t=outs[key]
                delta=int(t["outcome"]=="SUCCESS")-int(base["outcome"]=="SUCCESS")
                secondary=.6*(int(t["both"])-int(base["both"]))+.4*(int(bool(t["first"]))-int(bool(base["first"])))
                xx.append(v);yy.append(delta);ss.append(secondary);ww.append(1/(len(ex)*len(event["alternatives"])))
                geos.append(r["geometry"]);groups.append((int(key)==votes[1],int(key)==votes[2]))
                if delta:
                    contrasts[str(delta)]+=1;maps.add(r["geometry"])
                    cases.append(dict(name=r["name"],step=event["step"],votes=votes,alternative=int(key),
                        delta=delta,stock=event["stock"],distances=event["distance"],driver=r["driver"]))
    return np.asarray(xx),np.asarray(yy),np.asarray(ss),np.asarray(ww),geos,np.asarray(groups),dict(
        maps=len(files),maps_with_disagreement=has_branch,alternative_rows=len(xx),natural_examples=total_examples,
        terminal_branches=branches,drivers=drivers,patterns=shape,contrasts=contrasts,contrast_maps=len(maps),cases=cases)

def system(x,y,w,lmbd):
    weight=w/w.mean()
    gram=(x.T*weight)@x
    return np.linalg.solve(gram+lmbd*np.eye(len(gram)),x.T@(weight*y))

def fit_model(x,y,secondary,weights,groups,names,geos):
    center=np.median(x,axis=0);scale=np.maximum(np.std(x,axis=0),.60)
    norm=np.clip((x-center)/scale,-3,3)
    def design(z):
        return np.column_stack([np.ones(len(z)),z])
    target=y+.12*(y==0)*secondary
    yy=target;w=weights*np.where(y==0,1.,3.)
    keep=np.array([i for i,n in enumerate(names) if n in ("stock-sign","stock-absolute","fuel-distance",
        "repair-distance","distance-difference","fuel-slack","repair-slack","min-slack","opening","margin",
        "majority","three-way","first-view","degree","known","F-gradient","R-gradient","source-0-gap",
        "source-1-gap","source-2-gap","F0-gain","R0-gain","F1-gain","R1-gain","F0-detour","R0-detour")])
    x1=design(norm[:,keep])
    coefs=system(x1,yy,w,15.0)
    ridge=system(design(norm),y,weights*np.where(y==0,1.,5.),38.0)
    # Single interpretable threshold per source, predeclared scarcity penalty in effective maps.
    rules=[]
    candidates=["stock-sign","fuel-slack","repair-slack","distance-difference","known","source-0-gap",
        "source-1-gap","source-2-gap","F0-gain","R0-gain","min-slack","first-view","F-gradient","R-gradient"]
    axes=[names.index(n) for n in candidates]
    for who in ((True,False),(False,True),(True,True)):
        match=np.all(groups==who,axis=1)
        best=None
        for j in axes:
            if not match.any():continue
            cuts=np.unique(np.r_[0.,np.quantile(x[match,j],[.2,.4,.6,.8])])
            for cut in cuts:
                for sign in (-1,1):
                    use=match&(sign*x[:,j]>=sign*cut)
                    sz=len({geos[i] for i in np.flatnonzero(use)})
                    if sz<3:continue
                    wins=float((weights[use]*(y[use]>0)).sum());losses=float((weights[use]*(y[use]<0)).sum())
                    gain=(wins-1.25*losses)/(2.+weights[use].sum())*(sz/(5+sz))
                    key=(gain,wins-losses,sz)
                    if best is None or key>best[0]:
                        best=(key,dict(who=list(who),index=j,sign=sign,cut=float(cut),gain=gain,
                                       wins=wins,losses=losses,maps=sz))
        if best:rules.append(best[1])
    # Sign-specific conditional return with smoothing. Repeated snapshots on one geometry share its weight.
    bins=[]
    for who in ((True,False),(False,True),(True,True)):
        source=np.all(groups==who,axis=1)
        for low,hi in [(-1e5,-8),(-8,0),(0,8),(8,1e5)]:
            use=source&(x[:,0]>=low)&(x[:,0]<hi)
            bins.append(dict(who=list(who),lo=low,hi=hi,gain=float((weights[use]*y[use]).sum()/(2+weights[use].sum()))))
    return dict(keys=names,center=center.tolist(),scale=scale.tolist(),keep=keep.tolist(),ridge=ridge.tolist(),
                compact=coefs.tolist(),rules=rules,bins=bins)

def main():
    p=ArgumentParser();p.add_argument("--out",default="model.json");args=p.parse_args()
    files=sorted((HERE/"fit").glob("*.json"))
    x,y,secondary,w,geos,groups,report=samples(files)
    names=json.loads((HERE/"feature-schema.json").read_bytes())
    model=fit_model(x,y,secondary,w,groups,names,geos)
    logs=[json.loads(f.read_bytes()) for f in files]
    ox,oy,og=origin.training_data(logs,{r["name"]:r for r in rows("fit")})
    split=np.array([int(g[:8],16)%5==0 for g in og])
    interim=origin.train(ox[~split],oy[~split],og[~split])
    pred=origin.probabilities(ox[split],interim)
    cuts=np.unique(ox[~split,2])
    stock_cut=float(max(cuts,key=lambda c:np.mean((ox[~split,2]>=c)==oy[~split])))
    report["initial_kind_validation"]=dict(observations=int(split.sum()),geometries=len(set(og[split])),
        correct=int(((pred>=.5)==oy[split]).sum()),brier=float(np.mean((pred-oy[split])**2)),
        sign_2h_f_correct=int(((ox[split,2]>0)==oy[split]).sum()),
        trained_stock_cut=stock_cut,trained_stock_cut_correct=int(((ox[split,2]>=stock_cut)==oy[split]).sum()),
        sign_h_f_correct=int(((ox[split,3]>0)==oy[split]).sum()))
    initial=origin.train(ox,oy,og)
    extra=np.array([origin.additions(v,names,initial) for v in x])
    extra_mean=extra.mean(0);extra_sd=np.maximum(.2,extra.std(0))
    norm=np.clip((x-model["center"])/model["scale"],-3,3)[:,model["keep"]]
    z=np.column_stack((np.ones(len(x)),norm,np.clip((extra-extra_mean)/extra_sd,-3,3)))
    model.update(origin=initial,origin_mu=extra_mean.tolist(),origin_sd=extra_sd.tolist(),
        origin_coef=system(z,y+.10*(y==0)*secondary,w*np.where(y==0,1.,3.),16.).tolist())
    write(HERE/args.out,model)
    write(HERE/(args.out+".training.json"),dict(**report,files=[f.name for f in files],
          data_hash=hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()))
    print({k:v for k,v in report.items() if k!="cases"},flush=True)

if __name__=="__main__":
    main()
