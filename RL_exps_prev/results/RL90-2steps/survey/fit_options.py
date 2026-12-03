"""Train the static option selector and evaluate its cross-fitted decisions on the recorded physical trips."""
import json
from hashlib import sha256
import numpy as np
from option_gate import HERE,descriptors,expanded,fit_ridge,values,options,pick
from policy import ROOT

def main():
    folder=HERE/"option-data/9500-300"
    manifest=json.loads((folder/"registration.json").read_bytes())
    src=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    rows=list(map(json.loads,src.read_bytes().splitlines()[9500:9800]))
    x=[];y=[]
    for row,geom in zip(rows,manifest["rows"],strict=True):
        assert row["geometry"]==geom
        trip=json.loads((folder/(row["name"]+".json")).read_bytes());assert trip["geometry"]==geom
        y.append([t["outcome"]=="SUCCESS" for t in trip["results"]])
        grid=row["grid"];coords=[(x,y) for s in "FRB" for y,line in enumerate(grid) for x,c in enumerate(line) if c==s]
        x.append(descriptors(len(grid[0]),len(grid),coords[:4],coords[4]))
    x=np.asarray(x);y=np.asarray(y,float);keys=np.array([int(g[:8],16)%5 for g in manifest["rows"]])
    logs=[];best=None
    for lam in (40.,120.,360.,1000.):
        u=np.zeros_like(y)
        for i in range(5):
            ids=keys!=i;u[~ids]=values(fit_ridge(x[ids],y[ids],lam),x[~ids])
        for j,t in enumerate(options()):
            choice=pick(t,u);wins=int(y[np.arange(len(y)),choice].sum())
            logs.append(dict(regularization=lam,option=j,wins=wins,choices=np.bincount(choice,minlength=4).tolist()))
            rank=(wins,lam,-j)
            if best is None or rank>best:best=rank
    w,lam,j=best;result=dict(ridge=fit_ridge(x,y,lam),regularization=lam,option=-j,cross_fitted_wins=w,
        folds="sha256 geometry mod 5",count=len(y),baseline_wins=y.sum(0).astype(int).tolist(),
        oracle_union=int(y.max(1).sum()),cross_fits=logs,input="dimensions and relative Manhattan distances among services and exit")
    target=HERE/"options-fitted.json";target.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("cross-fit",w,"fixed options",result["baseline_wins"],"upper union",result["oracle_union"],"choice",-j,flush=True)

if __name__=="__main__":main()
