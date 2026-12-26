"""Descriptive causal-prefix diagnostics and the pre-registered paired future-event readout."""
import numpy as np
from common76 import DEV,G,HERE,ROOT,RUN,read,rows,save,sha


def score(labels):
    out=dict(n=len(labels),phase2=sum(e["phase2"] for e in labels))
    for arm in ("graph","replay"):
        a=[e[arm] for e in labels];y=[e["true_last"] for e in labels]
        out[arm]=dict(contains=sum(r["contains"] for r in a),start_top=sum(r["top"]==e["true_start"] for r,e in zip(a,labels)),
            last_correct=sum(int(np.argmax(r["last"]))==k for r,k in zip(a,y)),mean_size=float(np.mean([r["count"] for r in a])) if a else None,
            brier=float(np.mean([sum((p-float(i==k))**2 for i,p in enumerate(r["last"])) for r,k in zip(a,y)])) if a else None,
            mandatory_service_rows=sum(bool(r["mandatory"]) for r in a),
            mandatory_false=sum(bool(r["mandatory"]&~e["true_ever"]) for r,e in zip(a,labels)))
    out.update(strict=sum(e["replay"]["count"]<e["graph"]["count"] for e in labels),
        complete=sum(e["replay"]["complete"] for e in labels),single=sum(e["replay"]["proved_single"] for e in labels),
        false_single=sum(e["replay"]["proved_single"] and e["replay"]["top"]!=e["true_start"] for e in labels),
        incomplete=sum(not e["replay"]["complete"] for e in labels))
    return out


def describe(rr):
    ll=[e for r in rr for e in r["labels"]]
    return dict(maps=len(rr),all=score(ll),before=score([e for e in ll if not e["phase2"]]),after=score([e for e in ll if e["phase2"]]),
        complete=score([e for e in ll if e["replay"]["complete"]]),
        by_family={f:score([e for r in rr if r["family"]==f for e in r["labels"]]) for f in sorted({r["family"] for r in rr})})


def linears(data,arm):
    x=[];y=[];ids=[]
    for folder,r in data:
        file=folder/(r["name"]+".npz");assert sha(file)==r["sha"]
        with np.load(file) as z:
            feats=z[arm];legal=z["legal"]
            for i,e in enumerate(r["labels"]):
                if not e["phase2"]:continue
                q=feats[i][legal[i]];x.append(np.r_[q.mean(0),q.max(0)]);y.append(e["next_event"]);ids.append([r["name"],e["t"]])
    return np.array(x,np.float64),np.array(y),ids


def next_event(train,diag):
    out=RUN/"P-T";out.mkdir(exist_ok=False);result={};preds={}
    for arm in ("graph","replay"):
        x,y,_=linears(train,arm);z,t,ids=linears(diag,arm)
        mu=x.mean(0);sd=x.std(0);sd[sd<1e-8]=1.;x=(x-mu)/sd;z=(z-mu)/sd
        targets=np.eye(4)[y];bias=targets.mean(0)
        weights=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(targets-bias));hat=(z@weights+bias).argmax(1)
        np.savez_compressed(out/(arm+".npz"),mean=mu,std=sd,weights=weights,bias=bias)
        preds[arm]=hat;service=(t==1)|(t==2)
        result[arm]=dict(train=len(x),n=len(t),correct=int((hat==t).sum()),service_n=int(service.sum()),
            service_correct=int(((hat==t)&service).sum()),by_true={str(i):dict(n=int((t==i).sum()),correct=int(((hat==t)&(t==i)).sum())) for i in range(4)})
    save(out/"pairs.json",[dict(name=n,t=int(tick),true=int(v),graph=int(g),replay=int(r)) for (n,tick),v,g,r in zip(ids,t,preds["graph"],preds["replay"])])
    save(out/"result.json",result)


def manifest():
    frozen=RUN/"P-RT/frozen.pt";traces=RUN/"P-F/ppo.jsonl"
    files=[frozen,traces,DEV,HERE/"policy_impl.py",HERE/"inverse76.py",HERE/"prefix76.dll",HERE/"prefix76.cpp",HERE/"replay_dev.py",
        ROOT/"results/E-0068/policy_impl.py",ROOT/"results/E-0068/history68.py",ROOT/"results/E-0018/policy.py",
        ROOT/"results/E-0042/policy_impl.py",ROOT/"results/E-0032/policy_impl.py",G/"runs/dagger-frozen.pt",
        *[G/"guarded"/n for n in ("policy_impl.py","route_base.py","direction_base.py")],
        *[ROOT/"maze"/(n+".py") for n in ("grid","levels","environment","memory","interface")]]
    return dict(weights=frozen.relative_to(HERE).as_posix(),dev_reference=traces.relative_to(HERE).as_posix(),
        code_and_data={f.relative_to(ROOT).as_posix():sha(f) for f in files},score=read(RUN/"P-F/result.json")["ppo"]["score"])


def prefix_agreement():
    base={r["name"]:r for r in rows(RUN/"P00/episodes.jsonl")}
    paths={"graph":RUN/"P-D/graph.jsonl","replay":RUN/"P-D/replay.jsonl","ppo":RUN/"P-F/ppo.jsonl"}
    for arm,path in paths.items():
        compared=rows(path);assert len(compared)==len(base)==100
        for r in compared:
            g=base[r["name"]];k=g["steps"]-g["accepted"]
            if r["steps"]-r["accepted"]!=k or r["moves"][:k]!=g["moves"][:k]:raise ValueError((arm,r["name"],k))
    return dict(maps=100,comparisons=300,matched=True,total_prefix_ticks=sum(g["steps"]-g["accepted"] for g in base.values()),
        never_switched=sum(g["accepted"]==0 for g in base.values()))


if __name__=="__main__":
    from run76 import dataset
    out=RUN/"P-S";out.mkdir(exist_ok=False);rr=rows(RUN/"P-X/maps.jsonl");train=dataset()
    save(out/"diagnostics.json",describe(rr));save(out/"train.json",describe([r for d,r in train]))
    save(out/"prefix-check.json",prefix_agreement())
    if not (RUN/"P-T/result.json").is_file():next_event(train,[(RUN/"P-X",r) for r in rr])
    save(HERE/"handoff-manifest.json",manifest())
