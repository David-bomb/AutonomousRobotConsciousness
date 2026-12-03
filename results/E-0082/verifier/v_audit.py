"""Recount registered E82 splits, gates and physical comparisons from primary files."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=HERE.parent/"runs"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
T01=ROOT/"results/E-0020/train-t01/train.jsonl"


def rows(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def read(name):
    return json.loads((RUN/name).read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def split():
    pin=read("split-sha.json")
    assert sha(T01)==pin["banks"]["T01"]=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert sha(DEV)==pin["banks"]["dev"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    prior=set()
    for experiment in ("E-0056","E-0062","E-0071"):
        p=ROOT/"results"/experiment/"runs/split.json"
        assert sha(p)==pin["ancestors"][experiment]
        for group in json.loads(p.read_bytes()).values():prior.update(group)
    remaining=[r["name"] for r in rows(T01) if r["name"] not in prior]
    names=np.random.default_rng(82000).permutation(remaining).tolist()
    independent=dict(pilot=names[:32],fit=names[32:392],diagnostic=names[392:520],rl=names[520:776])
    assert read("split.json")==independent and sha(RUN/"split.json")==pin["split"]
    flat=[n for group in independent.values() for n in group]
    assert len(set(flat))==len(flat)==776 and not set(flat).intersection(prior)
    assert not set(flat).intersection(r["name"] for r in rows(DEV))
    runs=rows(RUN/"OP01-pilot.jsonl")
    assert [r["name"] for r in runs]==independent["pilot"]
    for r in runs:
        ticks=[t for t in range(r["steps"]) if t<3 or t%8==0][:12]
        assert [x["step"] for x in r["measurements"]]==ticks
    ms=sorted(x["ms"] for r in runs for x in r["measurements"])
    index=(len(ms)-1)*.95
    j=int(index)
    p95=ms[j]+(index-j)*(ms[j+1]-ms[j])
    cap=2 if p95>180 else 4 if p95>80 else 6
    covered=sum(x["worlds"]>0 for r in runs for x in r["measurements"])
    reported=read("OP01-cost.json")
    assert abs(p95-reported["p95"])<1e-10 and (len(ms),covered,cap)==(reported["n"],reported["covered"],reported["cap"])
    return dict(sizes={k:len(v) for k,v in independent.items()},split_sha=pin["split"],distinct_names=len(set(flat)),
                remaining_before_selection=len(remaining),measurements=len(ms),covered=covered,p95_ms=p95,cap=cap)


def reward(r):
    return int(r["status"]=="SUCCESS")+.04*(r["refuels"]>0)+.04*(r["repairs"]>0)-.0005*min(r["steps"],400)


def held():
    native=rows(RUN/"OP02d-diagnostic-base.jsonl")
    forks=rows(RUN/"OP02d-diagnostic-forks.jsonl")
    assert [r["name"] for r in native]==read("split.json")["diagnostic"] and len(native)==128
    summaries=read("OP02d-diagnostic-summary.json")
    covered=[r for r in native if r["counts"]["covered"]]
    for r in native:
        c=r["counts"]
        sched=sum(t<40 or (40<=t<=120 and t%8==0) for t in range(r["steps"]))
        assert c["scheduled"]==sched and sched>=c["unique"]>=c["covered"]>=c["selected"]
    rates={}
    denominator=sum(r["counts"]["covered"] for r in covered)
    for name in ("long_open","long_short"):
        numerator=sum(r["counts"][name] for r in covered)
        ratio=mean(r["counts"][name]/r["counts"]["covered"] for r in covered) if covered else None
        pooled=numerator/denominator if denominator else 0
        a=summaries["rates"][name]
        assert a["macro"]==ratio or abs(a["macro"]-ratio)<1e-12
        assert abs(a["pooled"]-pooled)<1e-12
        rates[name]=dict(macro=ratio,pooled=pooled,numerator=numerator,denominator=denominator)
    references={r["name"]:r for r in native}
    pairs=defaultdict(lambda:defaultdict(list))
    support=defaultdict(Counter)
    for r in forks:
        orig=references[r["name"]]
        baseline=r["branches"][str(r["base"])]
        assert baseline["moves"]==orig["moves"][r["step"]:] and baseline["status"]==orig["status"]
        for record in [*r["branches"].values(),*r["macro"].values()]:
            assert record["steps"]==len(record["moves"]) and abs(record["return"]-reward(record))<1e-12
        for mode,mm in r["macro"].items():
            action=r["advice"][mode]
            z=r["rules"]["short" if mode=="short" else "long"]
            rule={tuple(k):b for k,b in z["rules"][action]}
            key=tuple(mm["key"]) if mm["key"] is not None else None
            expected=z["open_intent"][action] if mode=="open" else rule.get(key,z["open_intent"][action])
            assert mm["intent"]==expected and mm["supported"]==(key in rule if key is not None else None)
            support[mode][str(mm["supported"])]+=1
        for mode in ("open","short","base"):
            for kind in ("first","macro"):
                la=r["advice"]["long"]
                ra=r["advice"].get(mode,r["base"])
                if kind=="first":
                    if la==ra:continue
                    p,q=[r["branches"][str(a)] for a in (la,ra)]
                else:
                    if mode=="base" or not r["macro"]:continue
                    p,q=r["macro"]["long"],r["macro"][mode]
                pairs[f"{kind}-long-{mode}"][r["name"]].append((p["success"]-q["success"],reward(p)-reward(q)))
    out={}
    for key,author in summaries["pairs"].items():
        by_map=pairs[key]
        values=[np.mean(v,axis=0) for v in by_map.values()]
        total=np.sum(values,axis=0) if values else np.zeros(2)
        universal=total/128
        conditional=total/len(values) if values else None
        np.testing.assert_allclose(universal,author["all_maps"],atol=1e-12,rtol=0)
        assert (len(values),sum(map(len,by_map.values())))==(author["maps"],author["states"])
        if values:np.testing.assert_allclose(conditional,author["map_mean"],atol=1e-12,rtol=0)
        out[key]=dict(maps=len(values),states=sum(map(len,by_map.values())),all_maps=universal.tolist(),
                      conditional=conditional.tolist() if values else None)
    return dict(maps=len(native),covered_maps=len(covered),rates=rates,forks=len(forks),pairs=out,macro_support=support)


def rl():
    planned=read("split.json")["rl"]
    rr=rows(RUN/"OP03p-train.jsonl")+rows(RUN/"OP03-train.jsonl")
    assert len(rr)==256 and [r["name"] for r in rr]==planned
    for i,r in enumerate(rr):
        ctl=r["control"]
        assert r["name"]==ctl["name"] and r["batch"]==1+i//16
        assert r["seed"]==int(np.random.SeedSequence([82003,1+i//16,i%16]).generate_state(1)[0])
        assert r["steps"]==len(r["moves"]) and ctl["steps"]==len(ctl["moves"])
        assert abs(reward(r)-r["sampled_return"])<1e-12 and abs(reward(ctl)-r["baseline_return"])<1e-12
        assert abs(reward(r)-reward(ctl)-r["advantage"])<1e-12
    updates=rows(RUN/"OP03p-updates.jsonl")+rows(RUN/"OP03-updates.jsonl")
    assert [u["batch"] for u in updates]==list(range(1,17))
    assert all(u["zero_grad"]==0 for u in updates[:2])
    return dict(pairs=len(rr),finishes=[sum(r["success"] for r in rr),sum(r["control"]["success"] for r in rr)],
                update_count=len(updates),positive_updates=sum(min(r["grad"],r["shift"],r["delta"])>0 for r in updates),
                matched_zero=[{k:u[k] for k in ("batch","zero_grad","grad","matched_zero_prob","matched_zero_weight")} for u in updates[:2]],
                peak_bytes=max(u["peak"] for u in updates))


def dev():
    final=read("OP03-selected.json")["tag"]
    sl=read("OP02s-selected.json")["tag"]
    tags=["OP00-base","OP00-long","OP02s-minus","OP02s-plus","OP03p-u02","OP03-u08","OP03-u16","OP04-open","OP04-short"]
    wins={}
    names={r["name"] for r in rows(DEV)}
    for tag in tags:
        rs=rows(RUN/(tag+"-dev.jsonl"))
        assert {r["name"] for r in rs}==names and len(rs)==100
        wins[tag]={r["name"] for r in rs if r["status"]=="SUCCESS"}
        assert len(wins[tag])==read(tag+"-score.json")["success"]
    assert max(tags[2:4],key=lambda t:len(wins[t]))==sl and max(tags[4:7],key=lambda t:len(wins[t]))==final
    pairs={tag:dict(gained=sorted(wins[final]-wins[tag]),lost=sorted(wins[tag]-wins[final]))
           for tag in ("OP00-base","OP00-long",sl,"OP04-open","OP04-short")}
    return dict(scores={t:len(wins[t]) for t in tags},final=final,supervised=sl,pairs=pairs)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("stage",choices=["split","held","rl","dev"])
    stage=cli.parse_args().stage
    result={"split":split,"held":held,"rl":rl,"dev":dev}[stage]()
    with (HERE/f"V82-AUDIT-1-{stage}.json").open("x", encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!="pairs"}))
