"""Read the registered E87 paired supervised and physical outcomes at the map level."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
RUN=EXP/"runs"


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def load(p):
    return torch.load(p,weights_only=True,map_location="cpu")


def held():
    data={}
    for arm in ("init","A","B"):
        data[arm]={}
        for m in rows(RUN/f"F87-H/{arm}.jsonl"):
            assert m["name"] not in data[arm]
            scores={}
            for key in m["frames"][0]["counts"]:
                vals=[f["counts"][key] for f in m["frames"]]
                if any(n for _,n in vals):
                    scores[key]=sum(x/n for x,n in vals if n)/sum(n>0 for _,n in vals)
            scores["lost_mass"]=sum(f["lost_mass"] for f in m["frames"])/len(m["frames"])
            assert set(scores)==set(m["scores"]) and max(abs(m["scores"][k]-v) for k,v in scores.items())<1e-12
            data[arm][m["name"]]=scores
        assert set(data[arm])==set(read(RUN/"F87-LOCK/split.json")["held"])
    rng=np.random.default_rng(87003)
    author=read(RUN/"F87-H/result.json")["paired"]
    contrasts={}
    for key in sorted(author):
        vals=np.array([vals[key]-data["A"][n][key] for n,vals in data["B"].items() if key in vals and key in data["A"][n]])
        draws=rng.choice(vals,size=(2000,len(vals)),replace=True).mean(axis=1)
        lo,hi=np.quantile(draws,[.025,.975])
        ref=author[key]
        assert abs(float(vals.mean())-ref["mean"])<1e-10
        assert max(abs(ref["interval"][0]-lo),abs(ref["interval"][1]-hi))<1e-10
        contrasts[key]=dict(n=len(vals),difference=float(vals.mean()),interval=[lo,hi],
                            improved=int((vals>0).sum()),worse=int((vals<0).sum()))
    fits={}
    initial=load(RUN/"F87-P/initial.pt")
    batches=read(RUN/"F87-A/batches.json")
    assert batches==read(RUN/"F87-B/batches.json")
    pilot=read(RUN/"F87-P/result.json")
    assert len(batches)==pilot["updates"]
    pool=set(read(RUN/"F87-LOCK/split.json")["fit"][:pilot["maps"]])
    for b in batches:
        assert len(b)==len({n for n,i in b})==8 and {n for n,i in b}<=pool
    for arm in ("A","B"):
        root=RUN/f"F87-{arm}"
        init=load(root/"initial.pt")
        assert all(torch.equal(v,init[k]) for k,v in initial.items())
        final=load(root/"final.pt")
        fits[arm]=dict(updates=len(rows(root/"updates.jsonl")),max_weight_delta=max(float((v-final[k]).abs().max()) for k,v in initial.items()))
    return dict(paired=contrasts,supervised=fits,batches_identical=True)


def native():
    archive={}
    summary={}
    for arm in ("init","A","B","RL"):
        table={r["name"]:r for r in rows(RUN/f"F87-E/{arm}.jsonl")}
        assert len(table)==100
        assert all(r["success"]==(r["status"]=="SUCCESS") and len(r["moves"])==r["steps"] for r in table.values())
        archive[arm]=table
        summary[arm]=dict(wins=sum(r["success"] for r in table.values()),steps=sum(r["steps"] for r in table.values()),
                          stops=Counter(r["status"] for r in table.values()))
    pairs={}
    for a,b in (("init","A"),("init","B"),("A","B"),("B","RL")):
        l,r=archive[a],archive[b]
        assert set(l)==set(r)
        pairs[a+"->"+b]=dict(gained=[n for n in r if r[n]["success"]>l[n]["success"]],
                              lost=[n for n in r if r[n]["success"]<l[n]["success"]],
                              different=sum(l[n]["moves"]!=r[n]["moves"] for n in r))
    rl=read(RUN/"F87-LOCK/split.json")["rl"][:128]
    samples=rows(RUN/"F87-RP/episodes.jsonl")+rows(RUN/"F87-RT/episodes.jsonl")
    assert [r["name"] for r in samples]==rl and len(set(rl))==128
    assert all(r["retained"]==len(range(r["phase"],r["steps"],8)) for r in samples)
    return dict(dev=summary,pairs=pairs,rl_maps=len(samples),rl_wins=sum(r["success"] for r in samples),
                rl_steps=sum(r["steps"] for r in samples),retained=sum(r["retained"] for r in samples))


if __name__=="__main__":
    result={**held(),**native()}
    with (HERE/"V87-SCORES.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
