"""Fit a shared return estimator on matched branches. Keep held calibration predictions."""
from collections import Counter,defaultdict
import numpy as np
from common import HERE,restore,read,write,sha,digest
from controller import MODES,CONFIG,features,choose

def records(lane):
    rows=[]
    for name,g,h in read(HERE/(lane+"-fields.json"))["files"]:
        p=HERE/(lane+"-fields")/(name+".json");assert sha(p)==h
        z=read(p);r=read(HERE/(lane+"-terminal")/(name+".json"))
        assert z["geometry"]==r["geometry"]==g and z["status"]==r["status"]
        if z["status"]!="eligible":continue
        assert z["prefix"]==r["prefix"] and z["view"]==r["view"] and z["native"]==r["native"]
        data={m:(np.array(a),n,ph) for m,(a,n,ph) in z["summaries"].items()}
        rows.append(dict(g=g,name=name,view=restore(z["view"]),q=np.array(z["q"]),own=z["native"],data=data,
                  outcomes={int(k):b["outcome"]=="SUCCESS" for k,b in r["branches"].items()},branches=r["branches"]))
    return rows

def dataset(rows):
    x=[];y=[];groups=[];weights=[]
    for r in rows:
        own=r["own"];out=r["outcomes"];examples=[]
        for m in MODES:
            if r["data"][m][1]==0:continue
            for a in out:
                if a!=own:examples.append((features(r["view"],r["q"],r["data"][m],own,a),int(out[a])-int(out[own])))
        for f,adv in examples:
            x.append(f);y.append(adv);groups.append(int(digest(("replay-folds|"+r["g"]).encode())[:8],16)%5);weights.append(1/len(examples))
    return np.array(x),np.array(y),np.array(groups),np.array(weights)

def fit(x,y,w,penalty):
    center=np.average(x,axis=0,weights=w);scale=np.sqrt(np.average((x-center)**2,axis=0,weights=w)).clip(.001)
    center[0]=0;scale[0]=1;scaled=(x-center)/scale;reg=np.eye(len(center))*penalty;reg[0,0]=.01
    coef=np.linalg.solve(scaled.T@(scaled*w[:,None])+reg,scaled.T@(w*y))
    return center,scale,coef

def evaluate(rows,model):
    result={};first={}
    for m in MODES:
        for gate in CONFIG:
            c=Counter();f=[]
            for r in rows:
                own=r["own"];out=r["outcomes"];a=choose(r["view"],r["q"],m,gate,r["data"],model)
                c["cases"]+=1;c["success"]+=out[a];c["w9"]+=out[own]
                if a!=own:
                    c["changed"]+=1;v=int(out[a])-int(out[own]);c[str(v)]+=1;f.append([r["name"],own,a,v])
            result[m+"/"+gate]=dict(c);first[m+"/"+gate]=f
    return dict(counts=result,choices=first)

def main():
    train,cal=records("fit"),records("cal");x,y,group,w=dataset(train);vals=[]
    for reg in (1,4,16,64,256):
        err=[]
        for j in range(5):
            active=group!=j;center,scale,coef=fit(x[active],y[active],w[active],reg);test=~active
            err.append(np.average((((x[test]-center)/scale@coef)-y[test])**2,weights=w[test]))
        vals.append([reg,float(np.mean(err)),list(map(float,err))])
    best=min(vals,key=lambda z:z[1])[0];model=fit(x,y,w,best)
    write(HERE/"return-head.json",dict(center=model[0].tolist(),scale=model[1].tolist(),weights=model[2].tolist(),
          regularization=best,cv=vals,training_states=len(train),calibration_states=len(cal),weighted_rows=len(x),
          targets={str(k):int(v) for k,v in Counter(y).items()},training=sha(HERE/"fit-terminal.json")))
    write(HERE/"causal-calibration.json",dict(train=evaluate(train,model),cal=evaluate(cal,model)))
    print("head",len(train),len(cal),len(x),best,flush=True)
if __name__=="__main__":main()
