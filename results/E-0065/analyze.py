from collections import Counter
import os
from data import BANKS,HERE,RUNS,bank,groups,lines,read,save,sha
from policy_impl import G


def pairs(old,new):
    a,b=[{r["name"]:r for r in rr} for rr in (old,new)]
    assert len(a)==100 and set(a)==set(b)
    return dict(gained=sorted(k for k in a if b[k]["success"]>a[k]["success"]),
                lost=sorted(k for k in a if b[k]["success"]<a[k]["success"]),
                identical=sum(a[k]["moves"]==b[k]["moves"] for k in a))


def main():
    lock=read(HERE/"actor-lock.json")
    assert all(sha(HERE/k)==h for k,h in lock.items())
    source=RUNS/"MT01";d1=read(source/"summary.json")
    data=bank("train");fit,hold,rl=groups(data)
    split_names={}
    for split,ii in (("train",fit),("held",hold)):
        rows=lines(source/(split+".jsonl"))
        assert [r["name"] for r in rows]==[data[i]["name"] for i in ii]
        assert sha(source/(split+".jsonl"))==d1["hashes"][split]
        split_names[split]=dict(planned=len(rows),with_any_label=sum(any(e["reason"]=="label" for e in r["events"]) for r in rows),
            nontrivial=sum(any(e.get("components",0)>1 for e in r["events"]) for r in rows))
    sup=lines(RUNS/"MT02P/updates.jsonl")+lines(RUNS/"MT02T/updates.jsonl")
    fitnames={data[i]["name"] for i in fit}
    assert [r["update"] for r in sup]==list(range(1,161)) and all(n in fitnames for r in sup for n,_ in r["names"])
    trials=[];updates=[]
    for phase in ("MT04P","MT04T"):
        root=RUNS/phase;meta=read(root/"summary.json")
        rows=lines(root/"episodes.jsonl");trials+=rows
        assert sha(root/"episodes.jsonl")==meta["episodes"] and sha(root/"model.pt")==meta["weights"]
        metrics=lines(root/"updates.jsonl")
        for m in metrics:
            assert sha(root/f'u-{m["update"]:02}.pt')==m["weights"]
        updates+=metrics
    assert [r["update"] for r in updates]==list(range(1,33))
    assert [r["sampled"]["name"] for r in trials]==[data[i]["name"] for i in rl]
    for r in trials:
        assert r["sampled"]["name"]==r["control"]["name"]
        for k in ("sampled","control"):
            ep=r[k]
            assert len(ep["moves"])==ep["steps"] and sum(ep["geometry"].values())==ep["steps"]
            margin=(ep["d_start"]-ep["d_end"])/max(1,ep["d_start"])
            reward=ep["success"]+.1*max(-1,min(1,margin))-.001*min(ep["steps"],150)
            assert abs(reward-ep["reward"])<1.e-12
        assert abs(r["advantage"]-(r["sampled"]["reward"]-r["control"]["reward"]))<1.e-12
    ref=G.parent/"runs/G05-u12-dev.jsonl"
    assert sha(ref)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    e38=HERE.parent/"E-0038/evaluation/W04/outcomes.jsonl"
    episodes={"G05":lines(ref),"E38":lines(e38)}
    for phase in ("MT03U","MT03L","MT03S","MT05S","MT05U","MT05X"):
        root=RUNS/phase
        assert sha(root/"episodes.jsonl")==read(root/"summary.json")["episodes"]
        episodes[phase]=lines(root/"episodes.jsonl")
    sums={}
    for phase,rows in episodes.items():
        fam={}
        for f in sorted({r["family"] for r in rows}):
            rr=[r for r in rows if r["family"]==f]
            fam[f]=dict(success=sum(r["success"] for r in rr),accepted_maps=sum(r.get("accepted",0)>0 for r in rr),
                accepted=sum(r.get("accepted",0) for r in rr),changed=sum(r.get("changed",0) for r in rr))
        sums[phase]=dict(success=sum(r["success"] for r in rows),families=fam,
            terminal=dict(Counter(r["status"] for r in rows)),steps=sum(r["steps"] for r in rows),
            accepted=sum(r.get("accepted",0) for r in rows),accepted_maps=sum(r.get("accepted",0)>0 for r in rows),
            changed=sum(r.get("changed",0) for r in rows),changed_maps=sum(r.get("changed",0)>0 for r in rows),
            matched=sum(r.get("matched",0) for r in rows),reasons=dict(sum((Counter(r.get("geometry",{})) for r in rows),Counter())))
    paired={a+"_"+b:pairs(episodes[a],episodes[b]) for a,b in (
        ("MT03U","MT03L"),("MT03L","MT03S"),("MT03S","MT05S"),("MT05U","MT05S"),("MT05X","MT05S"),("G05","MT05S"),("E38","MT05S"))}
    train=dict(pairs=len(trials),success={k:sum(r[k]["success"] for r in trials) for k in ("sampled","control")},
        steps={k:sum(r[k]["steps"] for r in trials) for k in ("sampled","control")},
        gradient_updates=sum(m["gradient"]>0 for m in updates),peak=max(m["peak"] for m in updates),
        decisions=sum(m["decisions"] for m in updates),pilot=updates[0],supervised_peak=max(m["peak"] for m in sup))
    freeze=dict(phase="MT05S",mode="S",weights="runs/MT04T/model.pt",weights_sha256=sha(RUNS/"MT04T/model.pt"),
        reference="runs/MT05S/episodes.jsonl",reference_sha256=sha(RUNS/"MT05S/episodes.jsonl"),
        code_lock=sha(HERE/"actor-lock.json"),dev=BANKS["dev"][1],success=sums["MT05S"]["success"])
    save(HERE/"freeze.json",freeze)
    save(HERE/"results.json",dict(split=split_names,held=read(RUNS/"MT02H/summary.json"),training=train,
           dev=sums,paired=paired,freeze=freeze,sources=dict(E38=sha(e38),G05=sha(ref))))


if __name__=="__main__":main()
