"""Learn when a single early deviation improves terminal success or the first fuel reading."""
import json
import numpy as np
from fit_capacity_causal import fit,probability
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def read_samples():
    groups=[[],[]]
    for index in range(1600):
        row=json.loads((SURVEY/"combined-return-data"/f"{index:05}.json").read_bytes())
        assert row["index"]==index
        base=int(row["baseline"]=="SUCCESS")
        for branch in row["branches"]:
            terminal=int(branch["outcome"]=="SUCCESS")-base
            direction=int(branch["alternative_df"]<0)-int(branch["ordinary_df"]<0)
            groups[int(index%7==0)].append((branch["x"],terminal,direction,1/len(row["branches"])))
    return [tuple(np.asarray(v) for v in zip(*group)) for group in groups]


def main():
    measurement=SURVEY/"combined-return-data.json"
    record=json.loads(measurement.read_bytes())
    assert record["fit"] and record["model"]==digest(SURVEY/"combined_action.py")
    (x,terminal,direction,mass),(xv,tv,dv,_)=read_samples()
    parameters=[];bias=[];metrics={};info={}
    for tag,target in (("terminal",terminal),("fuel",direction)):
        useful=target!=0
        pos=int(sum(target>0));neg=int(sum(target<0))
        if min(pos,neg)<10:
            p=np.stack([np.zeros(x.shape[1]),np.ones(x.shape[1]),np.zeros(x.shape[1])]);b=-40.
        else:
            p,b=fit(x[useful],(target[useful]>0).astype(float),mass[useful])
        parameters.append(p);bias.append(b)
        info[tag]=dict(positive=pos,negative=neg,tied=int(sum(~useful)))
    forecasts=[probability(xv,p,b) for p,b in zip(parameters,bias)]
    for name,score in zip(("terminal","fuel","both"),[*forecasts,np.minimum(*forecasts)]):
        for cut in (.35,.50,.65,.80):
            apply=score>=cut
            metrics[f"{name}-{cut}"]=dict(accept=int(sum(apply)),rescued=int(sum(apply&(tv>0))),
                lost=int(sum(apply&(tv<0))),fuel_better=int(sum(apply&(dv>0))),fuel_worse=int(sum(apply&(dv<0))))
    path=SURVEY/"combined-credit-weights.npz"
    if not path.exists():np.savez(path,parameters=parameters,bias=bias)
    with np.load(path) as w:assert np.allclose(w["parameters"],parameters) and np.allclose(w["bias"],bias)
    put(SURVEY/"combined-credit-fit.json",encode(dict(fit_maps=1371,held_maps=229,train_examples=len(x),
        held_examples=len(xv),training_labels=info,held_single_action=metrics,weights=digest(path),
        measurement=digest(measurement),plan=digest(HERE/"combined-credit-plan.json"))))
    print(info,flush=True)


if __name__=="__main__":main()
