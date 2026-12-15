from collections import Counter
import os
from experiment import BANKS,G,HERE,RUNS,bank,lines,load,panel,save,sha


def pair(a,b):
    a,b = [{r["name"]:r for r in rows} for rows in (a,b)]
    assert len(a)==100 and set(a)==set(b)
    return dict(gained=sorted(k for k in a if b[k]["success"]>a[k]["success"]),
                lost=sorted(k for k in a if b[k]["success"]<a[k]["success"]),
                identical=sum(a[k]["moves"]==b[k]["moves"] for k in a))


def main():
    raw=lines(RUNS/"FL01/episodes.jsonl")
    a,t=panel(bank("train"))
    assert set(a).isdisjoint(t) and len(raw)==240
    counted=[Counter(),Counter()]
    for r in raw:
        assert len(r["moves"])+1==len(r["flags"])==len(r["visits"])
        for flags,visits in zip(r["flags"],r["visits"]):
            for k,mask in enumerate(flags):
                real,e20,loc,g,neg,direct=[bool(mask&(1<<i)) for i in range(6)]
                assert real==(visits[k]>0) and (not e20 or loc) and (not loc or g)
                counted[k].update(dict(views=1,truth=real,e20=e20,local=loc,graph=g,negative=neg,
                    extra=g and not loc,false_pos=g and not real,false_neg=neg and real,
                    unknown=not (g or neg),direct=direct))
    audit=load(RUNS/"FL01/summary.json")
    for k,c in enumerate(counted):
        assert all(audit["counts"][k][key]==v for key,v in c.items())
    ref=G.parent/"runs/G05-u12-dev.jsonl"
    assert sha(ref)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    dev={"G05":lines(ref)}
    for phase in ("FL02G","FL02L","FL04G","FL04L"):
        root=RUNS/phase
        assert sha(root/"episodes.jsonl")==load(root/"summary.json")["episodes_sha256"]
        dev[phase]=lines(root/"episodes.jsonl")
    by={p:dict(n=len(rows),success=sum(r["success"] for r in rows),
         terminal=dict(Counter(r["status"] for r in rows)),family=dict(Counter(r["family"] for r in rows if r["success"])))
        for p,rows in dev.items()}
    metrics=[]; ep=[]
    for p in ("FL03p","FL03t"):
        metrics+=lines(RUNS/p/"metrics.jsonl")
        ep+=lines(RUNS/p/"episodes.jsonl")
    assert len(ep)==256 and len(metrics)==16
    train=bank("train")
    assert [r["name"] for r in ep]==[train[i]["name"] for i in t]
    assert [r["name"] for r in raw]==[train[i]["name"] for i in a]
    for r in ep:
        assert len(r["moves"])==r["steps"] and r["reward"]==float(r["success"])-.0005*min(r["steps"],150)
    pairs={i+"_"+j:pair(dev[i],dev[j]) for i,j in (
        ("G05","FL02G"),("G05","FL04G"),("FL02L","FL02G"),("FL02G","FL04G"),("FL04L","FL04G"))}
    save(HERE/"results.json",dict(audit=audit,dev=by,paired=pairs,training=dict(n=len(ep),
        steps=sum(r["steps"] for r in ep),success=sum(r["success"] for r in ep),
        peak=max(m["peak_reserved"] for m in metrics),pilot=metrics[0])))
    targets=[HERE/"policy_impl.py",HERE/"experiment.py",HERE/"replay_dev.py",RUNS/"FL03t/u16.pt",RUNS/"FL04G/episodes.jsonl",
             G/"policy_impl.py",G/"direction_base.py",G/"route_base.py",G.parent/"runs/G05-u12.pt",HERE.parent/"E-0018/policy.py"]
    save(HERE/"freeze.json",dict(weights="runs/FL03t/u16.pt",mode="global",dev=BANKS["dev"][1],
        files={os.path.relpath(p,HERE).replace(os.sep,"/"):sha(p) for p in targets}))


if __name__=="__main__":
    main()
