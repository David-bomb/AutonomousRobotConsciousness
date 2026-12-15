from common import HERE,read,write,restore,sha
from readout import field,comparison
from worlds import MODES,infer
from collections import Counter
from time import sleep
import hashlib
import numpy as np
import sys

def cache(source,lock):
    out=HERE/"return-fields"/source.name
    if out.exists():return
    rec=read(source);v=restore(rec["view"]);old=tuple(rec["previous"]);methods={}
    for m in MODES:
        votes,g,st,_=infer(v,old,m,lock["budget"])
        methods[m]=dict(votes=votes.tolist(),gradient=g.tolist(),stats=st.tolist())
    write(out,dict(methods=methods,source=sha(source),generator=sha(HERE/"layout-seal.json")))

def regress(x,y,wt,lam):
    center=np.average(x,axis=0,weights=wt);scale=np.maximum(np.sqrt(np.average((x-center)**2,axis=0,weights=wt)),.08)
    center[0]=0;scale[0]=1
    z=(x-center)/scale;penalty=np.eye(x.shape[1])*lam;penalty[0,0]=lam*.1
    w=np.linalg.solve((z.T*wt)@z+penalty,(z.T*wt)@y)
    return center,scale,w

def train():
    manifest=read(HERE/"terminal-manifest.json");rows=[];raw=Counter();geometries=set()
    for name,geo,checksum in manifest["records"]:
        source=HERE/"terminal"/(name+".json");assert sha(source)==checksum;rec=read(source)
        cachefile=HERE/"return-fields"/source.name;z=read(cachefile);assert z["source"]==checksum and z["generator"]==sha(HERE/"layout-seal.json")
        v=restore(rec["view"]);q=np.array(rec["scores"]);own=rec["baseline"];acts=rec["legal"];wb=rec["branches"][str(own)]["outcome"]=="SUCCESS"
        fold=int(hashlib.sha256(("return-cv|"+geo).encode()).hexdigest()[:8],16)%5
        for a in acts:
            if a==own:continue
            delta=int(rec["branches"][str(a)]["outcome"]=="SUCCESS")-int(wb);raw[str(delta)]+=1
            for m in MODES:
                pred=z["methods"][m];st=np.array(pred["stats"])
                if st[6]<2 or not st[7]:continue
                features=field(np.array(pred["votes"]),np.array(pred["gradient"]),st)
                xx=comparison(v,q,features,st,own,a);rows.append((xx,delta,1/(3*(len(acts)-1)),fold,geo,m,a))
        geometries.add(geo)
    x=np.stack([r[0] for r in rows]);y=np.array([r[1] for r in rows]);wt=np.array([r[2] for r in rows]);f=np.array([r[3] for r in rows])
    losses={};oof={}
    for lam in (1.,4.,16.,64.,256.):
        pred=np.empty(len(rows))
        for fold in range(5):
            keep=f!=fold;c,s,w=regress(x[keep],y[keep],wt[keep],lam);pred[~keep]=((x[~keep]-c)/s)@w
        losses[lam]=float(np.average((pred-y)**2,weights=wt));oof[lam]=pred
    best=min(losses.values());chosen=max(l for l,v in losses.items() if v<=1.01*best)
    c,s,w=regress(x,y,wt,chosen);evals={}
    for m in MODES:
        for threshold in (.035,.075,.16):
            selected={}
            for i,(_,delta,_,_,geo,family,a) in enumerate(rows):
                if family==m and oof[chosen][i]>=threshold and (geo not in selected or selected[geo][0]<oof[chosen][i]):
                    selected[geo]=(float(oof[chosen][i]),delta,a)
            vals=[r[1] for r in selected.values()]
            evals[m+"/"+str(threshold)]=dict(changes=len(vals),gains=vals.count(1),losses=vals.count(-1))
    write(HERE/"return-head.json",dict(weights=w.tolist(),center=c.tolist(),scale=s.tolist(),lambda_selected=chosen,cv_mse=losses,
          states=len(geometries),rows=len(rows),distinct_branch_contrasts=raw,oof=evals,manifest=sha(HERE/"terminal-manifest.json"),
          generator=sha(HERE/"layout-seal.json")))
    print("calibration",len(geometries),raw,evals,flush=True)

def main():
    lock=read(HERE/"layout-seal.json");assert all(sha(HERE/n)==v for n,v in lock["files"].items())
    done=set()
    while True:
        files=sorted((HERE/"terminal").glob("*.json"))
        for p in files:
            if p.name not in done:cache(p,lock);done.add(p.name)
        if (HERE/"terminal-manifest.json").exists() and len(done)>=len(read(HERE/"terminal-manifest.json")["records"]):break
        sleep(5)
    train()
if __name__=="__main__":main()
