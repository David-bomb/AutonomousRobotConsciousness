"""Paired geometry-block bootstrap for direction and physical effects."""
from common import HERE,read,write
from math import comb
import json
import numpy as np

def main():
    rng=np.random.default_rng(418091);result={};primary=read(HERE/"freeze.json")["primary"]
    for stage in ("direction-test","hold-1","hold-2"):
        p=HERE/(stage+".npz" if stage=="direction-test" else stage+"-direction.npz");z=np.load(p)
        meta=z["meta"];y=z["y"];rec={}
        for t,s in enumerate("FR"):
            mask=y[:,t]!=-9;active=(mask.sum(axis=1)>1)&(y[:,t]==1).any(axis=1);groups=np.unique(meta[:,0])
            def correct(k):
                prob=z[k][:,t];pick=np.where(mask,prob[:,:,2]-.05*prob[:,:,0],-99).argmax(axis=1)
                return y[np.arange(len(y)),t,pick]==1
            a=correct("connected")
            for control in ("disconnected","uniform"):
                b=correct(control);diff=(a.astype(int)-b.astype(int))*active
                numerator=np.array([diff[meta[:,0]==g].sum() for g in groups]);denom=np.array([active[meta[:,0]==g].sum() for g in groups])
                draw=rng.integers(len(groups),size=(5000,len(groups)))
                boot=numerator[draw].sum(axis=1)/denom[draw].sum(axis=1)
                rec[s+"/"+control]=dict(delta=numerator.sum()/denom.sum(),geometry_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
        result[stage]=rec
    physical={};combined=[];controls={k:{} for k in ("disconnected","uniform")}
    for stage in ("hold-1","hold-2"):
        rows=[json.loads(i) for i in (HERE/(stage+".jsonl")).read_bytes().splitlines()];d=[];alternate={k:[] for k in controls}
        for r in rows:
            row=read(HERE/("trips-"+stage)/(r["name"]+".json"))
            ok=lambda nm:row["routes"][row["chosen"][nm]]["outcome"]=="SUCCESS"
            d.append([r["tier"],int(ok(primary))-int(ok("wave9"))])
            for k in controls:alternate[k].append([r["tier"],int(ok("connected/both2"))-int(ok(k+"/both2"))])
        combined.extend([[stage+"-"+s,k] for s,k in d])
        physical[stage]=d
        for k in controls:controls[k][stage]=alternate[k]
    physical["combined"]=combined
    def paired(rows):
        groups=sorted({s for s,_ in rows});groups=[np.array([k for s,k in rows if s==g]) for g in groups]
        draws=sum(rng.choice(g,size=(5000,len(g)),replace=True).sum(axis=1) for g in groups)
        array=np.concatenate(groups);w=int((array==1).sum());l=int((array==-1).sum());n=w+l
        p=min(1.,2*sum(comb(n,j) for j in range(min(w,l)+1))/(2**n)) if n else 1.
        return dict(gains=w,losses=l,net=w-l,maps=len(array),exact_paired_sign_p=p,
                 stratified_bootstrap_net_95=np.quantile(draws,[.025,.975]).tolist())
    final={key:paired(rows) for key,rows in physical.items()};matched={}
    for family,panels in controls.items():
        panels["combined"]=[[key+"-"+t,d] for key,rows in panels.items() for t,d in rows]
        matched[family]={key:paired(rows) for key,rows in panels.items()}
    write(HERE/"uncertainty.json",dict(directions=result,physical=final,matched_active_physical=matched,replicates=5000,seed=418091))
if __name__=="__main__":main()
