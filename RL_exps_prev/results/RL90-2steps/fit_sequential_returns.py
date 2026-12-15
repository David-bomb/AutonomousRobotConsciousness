"""Fit one-deviation, joint and out-of-fold continuation values using actual terminal trips."""
import json
import numpy as np
from fit_capacity_causal import fit,probability
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def outcome(tree,path,head=None,threshold=.5):
    while path in tree["nodes"]:
        choose=False
        if head is not None:
            params,bias=head
            choose=all(probability(np.asarray(tree["nodes"][path]["x"]),p,b)>=threshold for p,b in zip(params,bias))
        path+="1" if choose else "0"
    return int(tree["leaves"][path]["outcome"]=="SUCCESS")


def rows(trees,method,downstream=None):
    table=[]
    for t in trees:
        for path,node in t["nodes"].items():
            q=[]
            for bit in "01":
                prefix=path+bit
                if method=="deep":
                    win=any(v["outcome"]=="SUCCESS" for k,v in t["leaves"].items() if k.startswith(prefix))
                else:
                    head=None if downstream is None else downstream[t["index"]%4]
                    win=outcome(t,prefix,head)
                q.append(int(win))
            table.append((node["x"],q[1]-q[0],1/len(t["nodes"])))
    return tuple(np.asarray(z) for z in zip(*table))


def train(table):
    x,y,w=table
    positive=int((y>0).sum());negative=int((y<0).sum())
    if min(positive,negative)<10:
        params=np.stack([np.zeros(x.shape[1]),np.ones(x.shape[1]),np.zeros(x.shape[1])]);bias=-40.
    else:
        mask=y!=0
        params,bias=fit(x[mask],(y[mask]>0).astype(float),w[mask])
    return ([params],[bias]),dict(nodes=len(y),wins=positive,losses=negative,abstain=min(positive,negative)<10)


def main():
    first=json.loads((SURVEY/"sequential-returns-800.json").read_bytes())
    total=1600 if first["extend"] else 800
    evidence=SURVEY/f"sequential-returns-{total}.json"
    assert evidence.is_file()
    trees=[json.loads((SURVEY/"sequential-return-data"/f"{i:05}.json").read_bytes()) for i in range(total)]
    assert len({t["geometry"] for t in trees})==total
    training=[t for t in trees if t["index"]%7];held=[t for t in trees if t["index"]%7==0]
    all_params=[];all_bias=[];reports={};fold_heads={};fold_report={}
    for k in range(4):
        fold_heads[k],fold_report[k]=train(rows([t for t in training if t["index"]%4!=k],"one"))
    heads={}
    for tag in ("one","deep","crossfit"):
        spec,info=train(rows(training,tag,fold_heads if tag=="crossfit" else None))
        heads[tag]=spec;reports[tag]=info;all_params+=spec[0];all_bias+=spec[1]
    heads["consensus"]=([all_params[0],all_params[2]],[all_bias[0],all_bias[2]])
    baseline=np.array([outcome(t,"") for t in held]);metrics={}
    for tag,spec in heads.items():
        for cut in (.5,.65,.8):
            trial=np.array([outcome(t,"",spec,cut) for t in held])
            metrics[f"{tag}-{cut}"]=dict(success=int(trial.sum()),rescued=int((trial>baseline).sum()),lost=int((trial<baseline).sum()))
    weights=SURVEY/"sequential-heads.npz";p=np.array(all_params);b=np.array(all_bias)
    if weights.exists():
        with np.load(weights) as z:assert np.allclose(z["parameters"],p) and np.allclose(z["bias"],b)
    else:np.savez(weights,parameters=p,bias=b)
    result=dict(plan=digest(HERE/"sequential-returns-plan.json"),menu=digest(HERE/"sequential-physics-menu.json"),
                physical_audit=digest(evidence),weights=digest(weights),training=len(training),held=len(held),
                training_targets=reports,downstream_folds=fold_report,baseline=int(baseline.sum()),held_trees=metrics)
    put(SURVEY/"sequential-returns-fit.json",encode(result));print(result,flush=True)


if __name__=="__main__":main()
