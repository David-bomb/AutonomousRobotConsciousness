"""Fit the conditional-completion residual to paired physical train returns."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from trips import HERE,Environment,Level,MOVES,banks,pair,np,torch
from post_policy import features
from scorer import viable
from torch.nn import functional as F

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--n",type=int,default=269)
    ap.add_argument("--dagger",type=int,default=100)
    ap.add_argument("--extra",type=int,default=0)
    args=ap.parse_args()
    records=[]
    for name,n in (("branches.jsonl",args.n),("branches2.jsonl",args.dagger),("branches-extra.jsonl",args.extra)):
        if n:
            records += [json.loads(s) for s in (HERE/name).read_bytes().splitlines()[:n]]
    maps={r["geometry"]:r for r in banks("fit")}
    vals=[]
    for rec in records:
        row=maps[rec["geometry"]]
        pts={s["step"]:s for s in rec["branches"]}
        if not pts:
            continue
        env=Environment(Level.parse("\n".join((row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]))))
        hist=(None,None)
        for step,action in enumerate(rec["baseline"]["actions"]):
            v=env.view
            if step in pts:
                t=pts[step]
                q,x,legal,active=features(v,hist,t["own"])
                if active:
                    y=np.zeros((8,2),np.float32)
                    future=rec["baseline"]["activated"] is None or rec["baseline"]["activated"]>=step
                    for a,(status,late,_) in t["outcomes"].items():
                        y[int(a)]=(status=="SUCCESS",late is not None and future)
                    vals.append((q,x,legal,y,t["own"],row["geometry"],viable(v,hist)))
            if step>=max(pts):
                break
            env.step(MOVES[int(action)])
            hist=pair(v)
    q,x,l,y,o,g,vi=map(np.asarray,zip(*vals))
    cache=HERE/(args.tag+".npz")
    np.savez_compressed(cache,q=q,x=x,l=l,y=y,o=o,g=g,v=vi)
    q,x,l,y,o,vi=map(torch.from_numpy,(q,x,l,y,o,vi))
    rets=y[:,:,0]+.08*y[:,:,1]
    delta=rets[:,:,None]-rets[:,None,:]
    pairmask=(delta>.04)&l[:,:,None]&l[:,None,:]
    n=Counter(str(geom) for geom,valid in zip(g,pairmask.any((1,2))) if valid)
    mass=delta.abs()*pairmask/(1+pairmask.sum((1,2))[:,None,None]).sqrt()
    mass*=torch.tensor([1./(1+n[t])**.45 for t in g])[:,None,None]
    out={}
    for label,reg in (("weak",.040),("full",.010)):
        w=torch.nn.Parameter(torch.zeros(x.shape[2]))
        opt=torch.optim.Adam([w],lr=.04)
        for iteration in range(160):
            estimate=q+x@w
            d=estimate[:,:,None]-estimate[:,None,:]
            loss=(F.softplus(-d)*mass).sum()/mass.sum()+reg*w.square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        metrics={}
        for thresh in (.5,1.,1.4):
            ranked=(q+x@w).detach()
            ranked[torch.arange(len(q)),o]+=thresh
            ranked.masked_fill_(~l,-1.e8)
            ranked.masked_fill_(~vi&(vi&l).any(1)[:,None],-1.e8)
            picks=ranked.argmax(1)
            diff=y[torch.arange(len(q)),picks,0]-y[torch.arange(len(q)),o,0]
            metrics[thresh]=[int((diff>0).sum()),int((diff<0).sum()),int((picks!=o).sum())]
        pack=dict(weights=w.detach().tolist(),threshold=1.,parent="spatialq3.json",active_prefixes=len(q),
                  episodes=len(records),geometries=len({r["geometry"] for r in records}),train=metrics,
                  features_sha256=sha256(cache.read_bytes()).hexdigest())
        (HERE/(args.tag+"-"+label+".post")).write_text(json.dumps(pack,indent=2))
        out[label]=metrics
    print("prefixes",len(q),"informative",int((delta>.5).logical_and(l[:,:,None]&l[:,None,:]).sum()),out,flush=True)
if __name__=="__main__":
    main()
