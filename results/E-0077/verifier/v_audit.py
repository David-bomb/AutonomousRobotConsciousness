"""V77-AUDIT-1. Equal-map held metrics, paired training outcomes and dev controls."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean
import json

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/"runs"


def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def held():
    cases=rows(RUN/"LS01H/episodes.jsonl")
    author=json.loads((RUN/"LS01H/summary.json").read_bytes())
    cohorts={k:[] for k in ("I","S","FI","FS")}
    changes=[]
    counts=Counter()
    for r in cases:
        events=[e for e in r["events"] if e["correct"]]
        counts["views"]+=len(r["events"])
        counts["eligible"]+=len(events)
        if not events:
            continue
        different=[e for e in events if set(e["S"])!=set(e["I"])]
        if different:
            changes.append(r["name"])
        counts["different"]+=len(different)
        counts["S_entirely_masked"]+=sum(bool(e["S"]) and not (set(e["S"]) & set(e["rank"])) for e in events)
        for k in cohorts:
            cohorts[k].append(mean(len(set(e[k])&set(e["correct"]))/max(1,len(e[k])) for e in events))
    rates={k:mean(values) for k,values in cohorts.items()}
    assert len({r["name"] for r in cases})==160 and set(changes)==set(author["changed_maps"])
    assert all(abs(rate-author["mass"][k])<1e-12 for k,rate in rates.items())
    return dict(maps=len(cases),eligible_maps=len(cohorts["S"]),changed_maps=len(changes),counts=counts,mass=rates,
                gain_pp=100*(rates["S"]-rates["I"]),changed_names=changes)


def native():
    result={}
    keys=("LS02U","LS02I","LS02S","LS04U","LS04I","LS04S")
    sets={}
    for stage in keys:
        rr=rows(RUN/stage/"episodes.jsonl")
        sets[stage]={r["name"] for r in rr if r["status"]=="SUCCESS"}
        assert len(rr)==len({r["name"] for r in rr})==100 and all(r["steps"]==len(r["moves"]) for r in rr)
        result[stage]=dict(finishes=len(sets[stage]),commands=sum(r["steps"] for r in rr),
                           success_steps=sum(r["steps"] for r in rr if r["status"]=="SUCCESS"))
    pairs={k:dict(gained=sorted(sets["LS04S"]-sets[k]), lost=sorted(sets[k]-sets["LS04S"])) for k in keys[:-1]}
    train=sum((rows(RUN/stage/"episodes.jsonl") for stage in ("LS03P","LS03T")),[])
    assert len(train)==400 and len({r["update"] for r in train})==40
    updates=sum((rows(RUN/stage/"updates.jsonl") for stage in ("LS03P","LS03T")),[])
    assert [r["update"] for r in updates]==list(range(1,41))
    for pair in train:
        a,b=pair["sampled"],pair["control"]
        assert (a["name"],a["family"])==(b["name"],b["family"])
        for r in (a,b):
            progress=max(-1,min(1,(r["d_start"]-r["d_end"])/max(1,r["d_start"])))
            assert abs(r["reward"]-(r["success"]+.12*progress-.0005*min(r["steps"],200)))<1e-10
            assert r["steps"]==len(r["moves"])
        assert abs(a["reward"]-b["reward"]-pair["advantage"])<1e-10
    fields={"scores": result, "comparisons_to_S":pairs, "training_pairs":len(train),
            "per_update":dict(Counter(r["update"] for r in train)),
            "paired_finishes":{label:sum(r[label]["success"] for r in train) for label in ("sampled","control")},
            "nonzero_joint_updates":sum(min(r["gradient"],r["weight_delta"],r["max_probability_delta"])>0 for r in updates),
            "peak":max(r["peak"] for r in updates),"max_cpu_gpu_difference":max(r["cpu_cuda_error"] for r in updates)}
    return fields


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("stage",choices=("held","native"))
    stage=cli.parse_args().stage
    data=(held if stage=="held" else native)()
    with (HERE/f"V77-AUDIT-1-{stage}.json").open("x", encoding="utf-8") as f:
        json.dump(data,f,indent=2)
    print(json.dumps({k:v for k,v in data.items() if k not in ("changed_names","comparisons_to_S","per_update")}))
