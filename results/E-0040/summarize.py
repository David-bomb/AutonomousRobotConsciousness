"""Read-only input checks and paired analysis from the published primary traces."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"


def obj(name):
    return json.loads((OUT/name).read_bytes())


def lines(name):
    return list(map(json.loads,(OUT/name).read_text(encoding="utf-8").splitlines()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_row(r):
    assert len(r["moves"])==r["steps"] and all(c in "01234567" for c in r["moves"])
    assert r["success"]==int(r["status"]=="SUCCESS") and r["status"] in ("SUCCESS","BROKEN","EMPTY","LIMIT")
    return r


def pair(x,y):
    assert set(x)==set(y)
    wins,losses,diverge=[],[],[]
    for k,a in x.items():
        b=y[k]
        if a["moves"]!=b["moves"]:
            first=next(i for i,(p,q) in enumerate(zip(a["moves"],b["moves"])) if p!=q)
            diverge.append(dict(name=k,step=first,from_move=a["moves"][first],to_move=b["moves"][first],
                                before=a["status"],after=b["status"]))
        else:
            assert tuple(a[q] for q in ("steps","status","refuels","repairs"))==tuple(b[q] for q in ("steps","status","refuels","repairs"))
        if b["success"]>a["success"]:
            wins.append(k)
        if b["success"]<a["success"]:
            losses.append(k)
    return dict(gain=wins,loss=losses,changed=len(diverge),first=diverge,net=len(wins)-len(losses))


def main():
    assert (OUT/"PH05-complete.json").exists()
    split=obj("split.json")
    assert sha(OUT/"split.json")==obj("split-sha.json")["sha256"]
    rl=obj("PH-RL-selected.json")
    sup=obj("PH02-selected.json")
    assert sha(OUT/"frozen.pt")==rl["sha256"]==sha(OUT/(rl["tag"]+".pt"))
    assert sha(OUT/"supervised.pt")==sup["sha256"]
    tags=("PH00","PH02-g35","PH02-g80","PH03-u02","PH04-u08","PH04-u16","PH04-u32","PH05")
    scores,runs={},{}
    for tag in tags:
        source=lines(tag+"-dev.jsonl")
        rs={r["name"]:checked_row(r) for r in source}
        assert len(source)==len(rs)==100
        score=obj(tag+"-score.json")
        assert score["statuses"]==dict(Counter(r["status"] for r in source))
        runs[tag]=rs
        scores[tag]=score
    contrasts={}
    for b,a in (("PH00",sup["tag"]),(sup["tag"],rl["tag"]),("PH00",rl["tag"]),("PH05",rl["tag"])):
        contrasts[b+" -> "+a]=pair(runs[b],runs[a])
    trips=lines("PH01-trips.jsonl")
    assert len(trips)==len({r["name"] for r in trips})==960
    for r in trips:
        checked_row(r)
    native=lines("PH03-train.jsonl")+lines("PH04-train.jsonl")
    assert len(native)==len({r["name"] for r in native})==1024
    training={}
    for k,groups in split.items():
        assert sum(len(v) for v in groups.values())==len(set.union(*(set(v) for v in groups.values())))==1024
        rows=[r for r in native if r["bank"]==k]
        assert [r["name"] for r in rows]==groups["rl"]
        for g in ("fit","diagnostic"):
            assert [r["name"] for r in trips if r["group"]==g and r["bank"]==k]==groups[g]
        train={r["name"]:checked_row(r) for r in rows}
        ctrl={r["name"]:checked_row(r["control"]) for r in rows}
        contrast=pair(ctrl,train)
        training[k]=dict(episodes=len(rows),steps=sum(r["steps"] for r in rows),
                 controls=sum(r["success"] for r in ctrl.values()),status=dict(Counter(r["status"] for r in rows)),
                 gain=contrast["gain"],loss=contrast["loss"])
    metrics={t:obj(t+"-ranking.json") for t in ("PH00","PH02","PH04-selected","PH05")}
    diag_index=lines("PH01-index.jsonl")
    examples,coverage=[],{}
    for k in ("T00","T01"):
        idx=[r for r in diag_index if r["group"]=="diagnostic" and r["bank"]==k]
        with np.load(OUT/f"PH01-{k}-diagnostic.npz") as db:
            ff,yy,mm=[db[z] for z in ("features","labels","meta")]
        assert len(idx)==len(ff)
        valid=yy.any(-1); has=ff[...,12].max(-1)>.5
        excess=ff[...,3].max(-1)>0
        false_compatible=(ff[...,10]>0)&~yy
        unrepresented=(yy&~(ff[...,10]>0)).any(-1)&valid&has
        coverage[k]=dict(snapshots=len(idx),label_pairs=int(valid.sum()),excess=int((valid&excess).sum()),
                         valid_no_joint=int((valid&~has).sum()),joint_with_false_direction=int((false_compatible.any(-1)&valid&has).sum()),
                         joint_missing_true_direction=int(unrepresented.sum()),tight_snapshots=int(mm[:,10].sum()))
        for ix,kind in np.argwhere(false_compatible.any(-1)&valid&has)[:4]:
            examples.append(dict(**idx[int(ix)],kind="FR"[kind],joint=ff[ix,kind,:,10].tolist(),true_moves=np.flatnonzero(yy[ix,kind]).tolist()))
    updates=lines("PH03-updates.jsonl")+lines("PH04-updates.jsonl")
    assert len(updates)==32 and all(u["device"]=="cuda:0" for u in updates)
    result=dict(supervised=sup,rl=rl,scores=scores,pairs=contrasts,training=training,ranking=metrics,
                coverage=coverage,counterexamples=examples,first_cuda=updates[0],
                nonzero_reward_packets=[sum(u["episodic_grad"][i]>0 for u in updates) for i in (0,1)],
                peak_bytes=max(u["peak_bytes"] for u in updates),
                sources={p.name:sha(p) for p in sorted(OUT.glob("*.jsonl"))})
    (OUT/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print({t:v["success"] for t,v in scores.items()},{k:(len(v["gain"]),len(v["loss"])) for k,v in contrasts.items()})


if __name__=="__main__":
    main()
