"""Compare paired terminal learning and immediate feasibility learning on held geometries."""
from collections import Counter
import json
import numpy as np
from prepare_wave3 import HERE,SURVEY,digest,encode,put

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-32,32)))

def fit(x,y,weight):
    mean=np.average(x,axis=0,weights=weight)
    scale=np.sqrt(np.average((x-mean)**2,axis=0,weights=weight)).clip(.15)
    design=np.column_stack([((x-mean)/scale).clip(-5,5),np.ones(len(x))])
    coef=np.zeros(design.shape[1]);reg=np.full(len(coef),.09);reg[-1]=.012
    for _ in range(60):
        p=sigmoid(design@coef)
        gradient=design.T@(weight*(p-y))/weight.sum()+reg*coef
        hessian=(design.T*(p*(1-p)*weight))@design/weight.sum()+np.diag(reg)
        step=np.linalg.solve(hessian,gradient);coef-=step
        if np.abs(step).max()<1e-9:break
    return np.stack([mean,scale,coef[:-1]]),coef[-1]

def probability(x,parameters,bias):
    center,scale,coef=parameters
    return sigmoid(((x-center)/scale).clip(-5,5)@coef+bias)

def main():
    data=[[],[]];groups=[Counter(),Counter()]
    for i in range(1600):
        r=json.loads((SURVEY/"capacity-causal-data"/f"{i:05}.json").read_bytes());val=int(i%7==0)
        base=r["parent"]=="SUCCESS";groups[val]["geometries"]+=1
        for b in r["branches"]:
            alternate=b["outcome"]=="SUCCESS"
            change=(1 if alternate and not base else -1 if base and not alternate else 0)
            u,v=b["truth"]
            data[val].append((b["features"],change,int(v)-int(u),1/len(r["branches"])))
            groups[val].update(branches=1,win=int(change==1),loss=int(change==-1),same=int(not change),
                               feasible_gain=int(v and not u),feasible_loss=int(u and not v))
    def rows(group):
        return tuple(np.asarray(c) for c in zip(*group))
    x,terminal,physical,wt=rows(data[0]);xv,tv,pv,wv=rows(data[1])
    enough=all(min((y==1).sum(),(y==-1).sum())>=10 for y in (terminal,physical))
    record=dict(plan=digest(HERE/"capacity-causal-plan.json"),training=dict(groups[0]),validation=dict(groups[1]),
                enough_events=bool(enough),proposals="first and maximum-margin distinct early proposals, with equal total weight per geometry")
    if enough:
        arrays=[];biases=[];metrics={}
        for name,y in (("terminal",terminal),("immediate",physical)):
            mask=y!=0;params,bias=fit(x[mask],(y[mask]>0).astype(float),wt[mask])
            arrays.append(params);biases.append(bias);p=probability(xv,params,bias)
            for threshold in (.5,.65,.8):
                apply=p>=threshold
                metrics[name+str(threshold)]=dict(allowed=int(apply.sum()),rescued=int(((tv>0)&apply).sum()),
                    lost=int(((tv<0)&apply).sum()),viable_gain=int(((pv>0)&apply).sum()),viable_loss=int(((pv<0)&apply).sum()))
        weights=SURVEY/"capacity-causal-weights.npz";a=np.array(arrays);bs=np.array(biases)
        if weights.exists():
            with np.load(weights) as d:assert np.allclose(a,d["parameters"]) and np.allclose(bs,d["bias"])
        else:np.savez(weights,parameters=a,bias=bs)
        record.update(metrics=metrics,weights=digest(weights))
    put(SURVEY/"capacity-causal-fit.json",encode(record));print(record,flush=True)

if __name__=="__main__":main()
