"""Pre-registered held comparison and paired dev reports. No environments are created."""
from collections import defaultdict, Counter
import json
from common import RUNS,HERE,DIP,TRAIN,bank,start,write,sha
import numpy as np


def observed():
    geo=RUNS/"Z01PT"
    out=start("Z01S",dict(held=sha(geo/"held.npz")))
    split=json.loads((RUNS/"Z01D2/split.json").read_bytes())["held"]
    with np.load(geo/"held.npz") as p, np.load(RUNS/"Z01D2/held.npz") as b:
        np.testing.assert_array_equal(p["y"],b["y"])
        with np.load(RUNS/"Z01D2/fit.npz") as fit:
            grouped=defaultdict(Counter)
            for n,diag,k,y in zip(fit["n"],fit["ctx"][:,1],fit["need"].sum(1),fit["y"]):
                for key in ((int(n),int(diag),int(k)),(int(n),)):
                    grouped[key][bool(y)]+=1
        priors=[]
        for n,diag,k in zip(p["length"],b["ctx"][:,1],p["k"]):
            c=grouped.get((int(n),int(diag),int(k)),grouped[int(n),])
            priors.append((1+c[True])/(2+c.total()))
        null_loss=-np.log(np.where(p["y"],priors,1-np.asarray(priors)))
        null_score=np.mean([null_loss[(p["length"]>1)&(p["map"]==m)].mean()
                            for m in np.unique(p["map"][p["length"]>1])])
        held_names=set(split)
        truth={r["name"]:"".join(r["grid"]) for r in bank(TRAIN) if r["name"] in held_names}
        source_open=np.fromiter((truth[split[m]][s]!="#" for m,s in zip(b["map"],b["s"])),bool)
        known_start=b["ctx"][:,6]>.5
        assert np.all(source_open[known_start])
        log_prob=np.column_stack((p["log_i"],p["log_j"]))
        loss=np.where(p["y"][:,None],-log_prob,-np.log(-np.expm1(log_prob)))
        domain={}
        for title,mask in (("public_open_start",known_start),("hidden_open_start",~known_start&source_open),
                           ("hidden_wall_start",~source_open)):
            mask=mask&(p["length"]>1)
            maps=np.unique(p["map"][mask])
            domain[title]=dict(segments=int(mask.sum()),maps=len(maps),positive=int(p["y"][mask].sum()),
                               logloss=np.mean([loss[mask&(p["map"]==m)].mean(0) for m in maps],axis=0).tolist() if len(maps) else [])
        vals=np.column_stack((p["y"],np.exp(p["log_i"]),np.exp(p["log_j"])))
        strata=defaultdict(lambda:[[],[]])
        for i in np.flatnonzero(p["length"]>1):
            key=(int(p["map"][i]),int(p["length"][i]),int(b["ctx"][i,1]),int(p["k"][i]))
            strata[key][int(p["support"][i])].append(i)
    bymap=defaultdict(list)
    for (m,length,diag,k),(no,yes) in strata.items():
        if yes and no:
            delta=vals[yes].mean(0)-vals[no].mean(0)
            bymap[m].append(dict(length=length,diagonal=diag,k=k,with_support=len(yes),without=len(no),
                                 delta=delta.tolist()))
    means={m:np.mean([s["delta"] for s in ss],axis=0) for m,ss in bymap.items()}
    write(out/"strata.json",{split[m]:ss for m,ss in bymap.items()})
    rows=[dict(name=split[m],family=split[m].split("-")[-2],delta=v.tolist()) for m,v in means.items()]
    write(out/"maps.json",rows)
    summary=dict(maps=len(rows),unmatched=len(split)-len(rows),strata=sum(len(v) for v in bymap.values()),
                 length_diagonal_unknown_fit_prior_logloss=float(null_score),
                 source_domain=domain,
                 columns=["observed","product","joint"],mean=np.mean(list(means.values()),axis=0).tolist() if means else [],
                 family={f:np.mean([r["delta"] for r in rows if r["family"]==f],axis=0).tolist()
                         for f in sorted({r["family"] for r in rows})})
    write(out/"result.json",summary)
    print(json.dumps(summary),flush=True)


def decode(p):
    rows=[json.loads(line) for line in p.read_bytes().splitlines()]
    result={r["name"]:r for r in rows}
    assert len(result)==len(rows)==100
    return result


def compare(left,right):
    assert left.keys()==right.keys()
    maps=[]
    for n,a in left.items():
        b=right[n]
        diff=next((i+1 for i,(x,y) in enumerate(zip(a["moves"],b["moves"])) if x!=y),None)
        if diff is None and len(a["moves"])!=len(b["moves"]):
            diff=min(a["steps"],b["steps"])+1
        maps.append(dict(name=n,family=a["family"],before=a["status"],after=b["status"],
                         change=b["success"]-a["success"],first_changed_command=diff,steps_before=a["steps"],
                         steps_after=b["steps"],proposals=b["proposals"],switches=b["switches"]))
    return dict(gained=sum(r["change"]>0 for r in maps),lost=sum(r["change"]<0 for r in maps),
                different=sum(r["first_changed_command"] is not None for r in maps),maps=maps)


def freeze():
    arms=["Z00","Z02U","Z02I","Z02J","Z04a","Z04b","Z04c"]
    summary={a:json.loads((RUNS/a/"result.json").read_bytes()) for a in arms}
    winner=min(arms[-3:],key=lambda a:(-summary[a]["success"],summary[a]["success_steps"],arms.index(a)))
    step=dict(Z04a=4,Z04b=8,Z04c=12)[winner]
    weights=RUNS/"Z03PT"/f"step-{step}.pt"
    assert sha(weights)==summary[winner]["weights"]
    traces={a:decode(RUNS/a/"outcomes.jsonl") for a in arms}
    comparison={f"{a}-{b}":compare(traces[a],traces[b]) for a,b in
                (("Z00","Z02U"),("Z00","Z02I"),("Z00","Z02J"),("Z02I","Z02J"),("Z02J",winner),("Z00",winner))}
    target=HERE/"evaluation"
    target.mkdir(exist_ok=True)
    write(target/"paired.json",comparison)
    files=[HERE/n for n in ("policy_impl.py","segments.py","guard_base.py","direction_base.py","route_base.py")]
    files += [DIP/"results/E-0018/policy.py",weights,RUNS/winner/"outcomes.jsonl"]
    intake=dict(arm="E-0045",run="Z05",actor="E-0045/policy_impl.py",
                weights=weights.relative_to(DIP/"results").as_posix(),reference=(RUNS/winner/"outcomes.jsonl").relative_to(DIP/"results").as_posix(),
                inputs={p.relative_to(DIP/"results").as_posix():sha(p) for p in files})
    write(target/"intake.json",intake)
    write(target/"selection.json",dict(winner=winner,step=step,weights=sha(weights),scores=summary))
    print(winner,sha(weights),flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["Z01S"]:
        observed()
    elif sys.argv[1:]==["freeze"]:
        freeze()
    else:
        raise ValueError("expected Z01S or freeze")
