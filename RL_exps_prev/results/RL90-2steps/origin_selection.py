"""Calibrate physical corrections on 600 train starts, select on 200, evaluate new frozen hundreds."""
import argparse
from collections import Counter
import json
import sys
from prepare_wave3 import HERE,ROOT,SURVEY,DIP,digest,encode,put

OUT=HERE/"origin-selection"
HOLD=HERE/"origin-policy-hold"
SOURCE=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
DEPENDENCIES=["survey/origin_vote_policy.py","survey/origin_samples.py","survey/origin_samples.dll",
              "survey/first_refuel.py","survey/global_atlas.py","survey/walk_grammar.py",
              "survey/grouped_search.py","origin-policy-plan.json","origin_selection.py"]


def rows(stage):
    if stage in ("fit","pick"):
        data=SOURCE.read_bytes().splitlines()
        return list(map(json.loads,data[7000:7600] if stage=="fit" else data[7800:8000]))
    p=HOLD/f"block-{stage}.jsonl"
    assert digest(p)==json.loads((HOLD/"manifest.json").read_bytes())["banks"][p.name]["sha256"]
    return list(map(json.loads,p.read_bytes().splitlines()))


def configurations(stage):
    if stage=="fit":return list(range(13))
    if stage=="pick":return [0,*json.loads((OUT/"fit.json").read_bytes())["shortlist"]]
    s=json.loads((OUT/"selection.json").read_bytes())
    for n,h in s["dependencies"].items():assert digest(HERE/n)==h
    return [0] if s["winner"] is None else [0,s["winner"]]


def summaries(stage,source,ids):
    values={k:Counter() for k in ids}
    for row in source:
        results=[]
        for k in ids:
            p=OUT/stage/(row["name"]+f".{k}.json")
            r=json.loads(p.read_bytes());assert r["geometry"]==row["geometry"] and len(bytes.fromhex(r["actions"]))==r["steps"]
            results.append(r["outcome"]=="SUCCESS")
        for k,win in zip(ids,results):
            values[k].update(success=int(win),rescued=int(win and not results[0]),lost=int(results[0] and not win))
    return values


def result(stage):
    ids=configurations(stage);r=rows(stage);s=summaries(stage,r,ids)
    if stage=="fit":
        groups=[summaries(stage,r[j:j+200],ids) for j in (0,200,400)]
        viable=[k for k in ids[1:] if s[k]["success"]>s[0]["success"] and
                sum(g[k]["success"]>=g[0]["success"] for g in groups)>=2]
        selected=sorted(viable,key=lambda k:(-s[k]["success"],s[k]["lost"],k))[:3]
        record=dict(shortlist=selected,overall=s,groups=groups,source=digest(SOURCE))
        put(OUT/"fit.json",encode(record))
    elif stage=="pick":
        eligible=[k for k in ids[1:] if s[k]["success"]>=s[0]["success"]]
        winner=min(eligible,key=lambda k:(-s[k]["success"],s[k]["lost"],ids.index(k)),default=None)
        record=dict(winner=winner,overall=s,dependencies={p:digest(HERE/p) for p in DEPENDENCIES},
                    manifest=digest(HOLD/"manifest.json"),parent=digest(DIP/"wave9/seal.json"),fit=digest(OUT/"fit.json"))
        put(OUT/"selection.json",encode(record))
    else:
        put(OUT/f"hold-{stage}.json",encode(dict(overall=s,selection=digest(OUT/"selection.json"))))
    print(stage,s,flush=True)


def run(stage,start,end):
    sys.path.insert(0,str(SURVEY))
    import torch
    from clone_wave4 import env_for
    from grouped_search import drive
    from origin_vote_policy import options,scores
    torch.set_num_threads(1)
    data=rows(stage);ids=configurations(stage);params=options()
    assert 0<=start<end<=len(data)
    folder=OUT/stage;folder.mkdir(parents=True,exist_ok=True)
    for i in range(start,end):
        row=data[i]
        drive(env_for(row),row,ids,"origin-policy",params,scores,folder)
        if (i+1-start)%50==0:print(stage,i+1,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["fit","pick","1","2"])
    p.add_argument("bounds",nargs="*",type=int);a=p.parse_args()
    if a.bounds:run(a.stage,*a.bounds)
    else:result(a.stage)
