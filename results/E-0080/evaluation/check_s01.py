"""Audit held predictions, proper joint scores, legal marginals and map-cluster paired estimates."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
sys.path.insert(0,str(BR))
from sensor_policy import MaskNet,encode
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def main():
    torch.set_num_threads(1)
    summary=read(BR/"S01-end.json")
    with np.load(BR/"L01-held.npz") as ds:
        data={k:ds[k] for k in ds.files}
    with np.load(BR/"S01-held-predictions.npz") as ds:
        pred={k:ds[k] for k in ds.files}
    for k in ("labels","kind","groups","moves","roots"):
        assert np.array_equal(data[k],pred[k])
    masks=np.arange(1,256)
    bits=((masks[:,None]>>np.arange(8))&1).astype(float)
    cross=np.stack([bits[:,i]*bits[:,j] for i in range(8) for j in range(i+1,8)],axis=1)
    chosen_targets=data["labels"]
    n=len(chosen_targets)
    ids=np.arange(n)
    valid=(data["moves"][:,None]&masks)==masks
    max_error=0.
    near_ties=0
    score_files={}
    for tag,reveal in (("both","FR"),("onlyF","F"),("onlyR","R"),("none","")):
        path=BR/("S01-"+tag+".pt")
        net=MaskNet()
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        score_files[tag]=sha(path)
        with torch.inference_mode():
            x,prior=encode(torch.from_numpy(data["raw"]),torch.from_numpy(data["readings"]),torch.from_numpy(data["kind"]),reveal)
            h=net.body(x.flatten(1))
            unary=(net.unary(h)+prior).double().numpy()
            pair=net.pair(h).double().numpy()
            delta=net.delta(h).double().numpy()
        for head in ("unary","joint","delta"):
            key=tag+"-"+head
            u=unary+delta if head=="delta" else unary
            ener=u@bits.T
            if head=="joint":
                ener+=pair@cross.T
            ener[~valid]=-np.inf
            logprob=ener-logsumexp(ener,axis=1,keepdims=True)
            probs=np.exp(logprob)
            marg=probs@bits
            nll=-logprob[ids,chosen_targets]
            err=float(np.max(abs(nll-pred[key+".nll"])))
            assert err<2e-4,(key,err)
            max_error=max(max_error,err)
            action=pred[key+".action"]
            assert np.all((data["moves"]>>action)&1)
            assert np.all(marg.max(1)-marg[ids,action]<3e-5)
            near_ties+=int(np.sum(action!=np.argmax(marg,axis=1)))
            assert np.array_equal(pred[key+".hit"],((chosen_targets+1)>>action)&1)
            exact=pred[key+".exact"]
            gaps=np.max(ener,axis=1)-ener[ids,chosen_targets]
            assert np.all(gaps[exact]<2e-4)
            cpu_exact=np.argmax(ener,axis=1)==chosen_targets
            conflicting=cpu_exact&~exact
            if conflicting.any():
                masked=ener[conflicting].copy()
                masked[np.arange(conflicting.sum()),chosen_targets[conflicting]]=-np.inf
                assert np.all(np.max(ener[conflicting],axis=1)-masked.max(1)<2e-4)
            for label,idx in (("all",ids),("F",ids[data["kind"]==0]),("R",ids[data["kind"]==1])):
                table=summary["summary"][key][label]
                assert len(idx)==table["n"]
                for metric in ("nll","exact","hit"):
                    assert abs(float(pred[key+"."+metric][idx].mean())-table[metric])<1e-7
    comparisons={}
    for key,v in summary["paired"].items():
        a,ending=key.split(" -> ")
        b,kind=ending.rsplit(" ",1)
        subset=np.ones(n,dtype=bool) if kind=="all" else data["kind"]=="FR".index(kind)
        group=data["groups"]
        unique=np.unique(group)
        samples=np.random.default_rng(8049).choice(unique,(2000,len(unique)),replace=True)
        den=np.bincount(group[subset],minlength=group.max()+1)[samples].sum(1)
        assert v["changed_actions"]==int(np.sum(pred[a+".action"][subset]!=pred[b+".action"][subset]))
        for metric in ("nll","hit","exact"):
            d=pred[b+"."+metric].astype(float)-pred[a+"."+metric].astype(float)
            summed=np.bincount(group[subset],weights=d[subset],minlength=group.max()+1)
            ci=np.quantile(summed[samples].sum(1)/den,[.025,.975])
            assert abs(float(d[subset].mean())-v[metric]["mean"])<1e-9 and np.allclose(ci,v[metric]["ci95"],rtol=0,atol=1e-9)
        if kind=="all":
            comparisons[key]=v
    result=dict(held=n,maps=len(np.unique(data["groups"])),heads=12,max_NLL_error=max_error,
                near_ties_with_different_CPU_argmax=near_ties,weights=score_files,paired=comparisons,
                primary_sha256=sha(BR/"S01-held-predictions.npz"))
    with (HERE/"S01-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print("S01",n,"examples, max error",max_error,"near ties",near_ties)
if __name__=="__main__":
    main()
