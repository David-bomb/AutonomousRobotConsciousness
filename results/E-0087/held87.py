"""Nested frame/map accuracy on registered withheld T01 geometries."""
from collections import defaultdict
import numpy as np
import torch
from common87 import RUN,read,rows,append,write,output,sha
from data87 import load_map
from policy_impl import FieldNet


def evaluate(model,a,i):
    x=torch.from_numpy(a["input"][i:i+1])
    legal=torch.from_numpy(a["legal"][i:i+1])
    mask=torch.ones((1,*x.shape[-2:]),dtype=torch.bool)
    probs=model(x,mask,legal).softmax(1)[0].numpy()
    bits=a["truth"][i]
    truth=((bits[None].astype(int)>>np.arange(8)[:,None,None])&1)!=0
    valid=bits>0
    group=a["group"][i]
    seen=a["seen"][i]
    ties=truth.sum(0)
    correct=np.take_along_axis(truth,probs.argmax(0)[None],0)[0]
    subsets=dict(all=valid,beacons=group>0,B=group==1,F=group==2,R=group==3,ordinary=group==0,
                 seen=seen,unseen=~seen,seen_beacon=seen&(group>0),unseen_beacon=~seen&(group>0),
                 single=ties==1,multiple=ties>1)
    counts={}
    for k,m in subsets.items():
        dest=m&valid
        counts[k]=[int(correct[dest].sum()),int(dest.sum())]
    weights=a["weight"][i]
    p=(probs*weights[None]).sum((1,2))
    t=(truth/np.maximum(ties,1)[None]*weights[None]).sum((1,2))
    total=float(t.sum())
    counts["physical"]=[int(total>0 and t[int(p.argmax())]/max(total,1e-12)>=t.max()/max(total,1e-12)-1e-7),int(total>0)]
    return dict(counts=counts,lost_mass=float(weights[~valid].sum()),action=int(p.argmax()),
                truth_mass=t.tolist())


def main():
    out=output("F87-H")
    source=RUN/"F87-D"
    split=read(RUN/"F87-LOCK/split.json")
    idx={r["name"]:r for r in rows(source/"maps.jsonl")}
    torch.set_num_threads(1)
    files={"init":RUN/"F87-P/initial.pt","A":RUN/"F87-A/final.pt","B":RUN/"F87-B/final.pt"}
    write(out/"weights.json",{k:sha(f) for k,f in files.items()})
    results={}
    with torch.inference_mode():
        for tag,file in files.items():
            model=FieldNet().eval()
            model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
            per_map={}
            for name in split["held"]:
                a=load_map(source,name)
                frames=[evaluate(model,a,i) for i in range(len(a["input"]))]
                scores={}
                for k in frames[0]["counts"]:
                    pairs=[frame["counts"][k] for frame in frames]
                    values=[num/den for num,den in pairs if den]
                    if values:scores[k]=float(np.mean(values))
                scores["lost_mass"]=float(np.mean([f["lost_mass"] for f in frames]))
                per_map[name]=scores
                append(out/(tag+".jsonl"),dict(name=name,family=idx[name]["family"],frames=frames,scores=scores))
            results[tag]=per_map
    summary={}
    families=sorted({idx[n]["family"] for n in split["held"]})
    for tag,maps in results.items():
        summary[tag]={}
        for fam in ["all","complex",*families]:
            sub=[v for n,v in maps.items() if fam=="all" or idx[n]["family"]==fam or
                 (fam=="complex" and idx[n]["family"] in ("mazes","trees","baffles"))]
            summary[tag][fam]={k:dict(mean=float(np.mean(arr)),n=len(arr)) for k in set().union(*(s.keys() for s in sub))
                               if (arr:=[s[k] for s in sub if k in s])}
    rng=np.random.default_rng(87003)
    comparisons={}
    for k in sorted(summary["B"]["all"]):
        diff=np.array([v[k]-results["A"][n][k] for n,v in results["B"].items() if k in v and k in results["A"][n]])
        draws=rng.choice(diff,(2000,len(diff)),replace=True).mean(1)
        comparisons[k]=dict(mean=float(diff.mean()),interval=np.quantile(draws,[.025,.975]).tolist(),n=len(diff),
                            improved=int((diff>0).sum()),worse=int((diff<0).sum()))
    write(out/"result.json",dict(summary=summary,paired=comparisons))


if __name__=="__main__":
    main()
