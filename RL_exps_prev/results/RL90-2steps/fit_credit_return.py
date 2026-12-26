"""Fit the same action model on autonomous, assisted, and reweighted autonomous physical returns."""
import json
import numpy as np
from fit_capacity_causal import fit,probability
from prepare_wave3 import HERE,SURVEY,digest,encode,put

TAGS=("ordinary","guide","corrected")
CUTS=(.35,.50,.65,.80)


def difference(cases,path,key):
    result=[]
    for bit in "01":
        p=path+bit
        while p not in cases:p+="0"
        item=cases[p]
        status=item["tail"]["outcome"] if key=="guide" and item["tail"] else item["ordinary"]
        result.append(int(status=="SUCCESS"))
    return result[1]-result[0]


def main():
    measurement=SURVEY/"terminal-credit.json"
    assert json.loads(measurement.read_bytes())["fit"]
    rows=[];held=[];train_geometries=0
    for i in range(1600):
        filename=f"{i:05}.json"
        tree=json.loads((SURVEY/"sequential-return-data"/filename).read_bytes())
        observed=json.loads((SURVEY/"terminal-credit-data"/filename).read_bytes())
        assert tree["geometry"]==observed["geometry"] and observed["index"]==tree["index"]==i
        if i%7==0:held.append(tree);continue
        train_geometries+=1
        for path,node in tree["nodes"].items():
            ordinary,guide=[difference(observed["cases"],path,k) for k in ("ordinary","guide")]
            rows.append((node["x"],ordinary,guide,1/len(tree["nodes"])))
    x,ordinary,guide,mass=(np.asarray(v) for v in zip(*rows))
    pars=[];biases=[];info={};results={}
    for tag in TAGS:
        y=guide if tag=="guide" else ordinary
        weights=mass*np.where(ordinary!=guide,4.,1.) if tag=="corrected" else mass
        keep=y!=0;pos=int(sum(y>0));neg=int(sum(y<0))
        if min(pos,neg)<10:
            par=np.stack([np.zeros(x.shape[1]),np.ones(x.shape[1]),np.zeros(x.shape[1])]);bias=-40.
        else:par,bias=fit(x[keep],(y[keep]>0).astype(float),weights[keep])
        info[tag]=dict(positive=pos,negative=neg,ties=int(sum(~keep)));pars.append(par);biases.append(bias)
        for cut in CUTS:
            baseline=wins=gain=loss=0
            for t in held:
                path="";own=""
                while own in t["nodes"]:own+="0"
                while path in t["nodes"]:
                    value=probability(np.asarray(t["nodes"][path]["x"]),par,bias)
                    path+="1" if value>=cut else "0"
                before=t["leaves"][own]["outcome"]=="SUCCESS"
                after=t["leaves"][path]["outcome"]=="SUCCESS"
                baseline+=before;wins+=after;gain+=after and not before;loss+=before and not after
            results[tag+str(cut)]=dict(w9=baseline,success=wins,rescued=gain,lost=loss)
    out=SURVEY/"credit-return-weights.npz";params=np.stack(pars);bias=np.array(biases)
    if not out.exists():np.savez(out,parameters=params,bias=bias)
    with np.load(out) as w:
        assert np.allclose(params,w["parameters"]) and np.allclose(bias,w["bias"])
    result=dict(training_geometries=train_geometries,held_geometries=len(held),nodes=len(x),informative=info,
                held_trees=results,weights=digest(out),measurement=digest(measurement),plan=digest(HERE/"credit-return-plan.json"))
    put(SURVEY/"credit-return-fit.json",encode(result));print(info,train_geometries,len(held),flush=True)

if __name__=="__main__":main()
