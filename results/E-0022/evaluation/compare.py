"""Покартные сравнения и разности тензоров сохранённых этапов. Среда не запускается."""
from collections import Counter
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from repeat import RESULTS, BRANCH, DEV, DEV_SHA, sha, outdir

REFERENCES={
    "Q03":{"Q00":"Q00/initial.jsonl"},
    "G04":{"G00":"G00-dev.jsonl","G01s":"G01s-e06-g05-dev.jsonl","G03":"G03-dev.jsonl"},
    "H04":{"H00":"H00/initial.jsonl","H01":"H01/imitation.jsonl","off":"H03/off.jsonl","no_sensors":"H03/no_sensors.jsonl"},
    "F04":{"F00":"E21-F00/dev.jsonl","F03":"E21-F03/dev.jsonl"},
    "S04":{"S00":"S00/episodes.jsonl","S01":"S01/episodes.jsonl"}}
WEIGHTS={
    "Q03":["Q00/initial.pt","Q02/frozen.pt"],
    "G04":["before.pt","supervised.pt","frozen.pt"],
    "H04":["H00/initial.pt","H01/imitation.pt","H02/frozen.pt"],
    "F04":["E21-F00/initial.pt","E21-F01/u24.pt"],
    "S04":["S01/input.pt","S02T/step-24.pt","S03-24/input.pt"]}
T00=RESULTS/"E-0020/train-extra/train.jsonl"
E18=RESULTS/"E-0018/data/train.jsonl"
I02=RESULTS/"E-0020/itinerary/runs/I02"
LOGS={"G04":["G02-train.jsonl"],"H04":["H02/train.jsonl"],"F04":["E21-F01/train.jsonl"],
      "S04":["S02P/episodes.jsonl","S02T/episodes.jsonl"]}


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def keyed(p,seed=None):
    records=[v for v in rows(p) if v.get("seed")==seed]
    table={v["name"]:v for v in records}
    assert len(table)==len(records)==100
    return table


def matched(a,b):
    assert set(a)==set(b)
    pairs=[]
    for name in a:
        x,y=a[name],b[name]
        diff=next((i for i,(l,r) in enumerate(zip(x["moves"],y["moves"])) if l!=r),None)
        if diff is None and len(x["moves"])!=len(y["moves"]):
            diff=min(len(x["moves"]),len(y["moves"]))
        pairs.append(dict(name=name,family=y["family"],before=x["status"],after=y["status"],
                          step_delta=y["steps"]-x["steps"],first_different_step=None if diff is None else diff+1))
    return dict(before=sum(x["success"] for x in a.values()),after=sum(x["success"] for x in b.values()),
                gained=sum(x["before"]!="SUCCESS" and x["after"]=="SUCCESS" for x in pairs),
                lost=sum(x["before"]=="SUCCESS" and x["after"]!="SUCCESS" for x in pairs),
                changed_moves=sum(x["first_different_step"] is not None for x in pairs),maps=pairs)


def weights(path):
    return torch.load(path,weights_only=True,map_location="cpu")


def compare(run):
    root=RESULTS/BRANCH[run]/"runs"
    dest=outdir(run)/run
    historical=keyed(I02/"rl-08.jsonl")
    final=keyed(dest/"outcomes.jsonl",230301 if run=="S04" else None)
    pairs={}
    for tag,file in REFERENCES[run].items():
        before=keyed(root/file,230301 if tag=="S01" else None)
        pairs[tag]=matched(before,final)
        if tag in {"S00","Q00","G00","off"}:
            assert all(x["moves"]==historical[n]["moves"] and x["status"]==historical[n]["status"] for n,x in before.items())
    files=WEIGHTS[run]
    tensor={}
    base=weights(I02/"frozen.pt")
    for left,right in zip(files,files[1:]):
        a,b=weights(root/left),weights(root/right)
        assert a.keys()==b.keys()
        deltas={k:float((v.double()-a[k].double()).abs().max()) for k,v in b.items()}
        tensor[left+" -> "+right]=deltas
        if run!="F04":
            prefix="planner." if run=="G04" else "base."
            assert all(torch.equal(net[prefix+k],v) for net in [a,b] for k,v in base.items())
    banks=[E18,T00] if run=="H04" else [E18] if run=="F04" else [T00]
    expected_hash={E18:"e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65",
                   T00:"def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"}
    bank_sha={p.relative_to(RESULTS).as_posix():sha(p) for p in banks}
    assert all(sha(p)==expected_hash[p] for p in banks)
    assert sha(DEV)==DEV_SHA
    source_rows=[r for p in banks for r in rows(p)]
    train_names={x["name"] for x in source_rows}
    assert not train_names.intersection(final)
    grids={tuple(x["grid"]) for x in source_rows}
    assert all(tuple(x["grid"]) not in grids for x in rows(DEV))
    if run=="Q03":
        samples=[json.loads(p.read_bytes())["name"] for task in ["Q01p","Q01"] for p in (root/task).glob("case-*.json")]
    else:
        samples=[v["name"] for file in LOGS[run] for v in rows(root/file)]
    assert samples and set(samples)<=train_names
    out=dict(run=run,source_sha256={f:sha(root/f) for f in files+list(REFERENCES[run].values())},
             train_bank_sha256=bank_sha,train_episodes_or_rollins=len(samples),distinct_train_maps=len(set(samples)),
             dev_name_overlap=0,train_dev_identical_grids=0,outcomes=Counter(x["status"] for x in final.values()),
             max_abs_tensor_deltas=tensor,pairs=pairs)
    if run=="S04":
        phases=["S01","S03-08","S03-16","S03-24"]
        by_phase={}
        for phase in phases:
            by_seed={}
            for seed in range(230301,230305):
                items=keyed(root/phase/"episodes.jsonl",seed)
                by_seed[seed]={"score":sum(v["success"] for v in items.values()),
                              "winner_steps":sum(v["steps"] for v in items.values() if v["success"]),
                              "terminal_cycles":sum(v["terminal_cycle"] is not None for v in items.values())}
            by_phase[phase]=by_seed
        out["four_seed_results"]=by_phase
        rank=lambda phase:(sum(r["score"] for r in by_phase[phase].values()),
                           -sum(r["winner_steps"] for r in by_phase[phase].values()),-int(phase.split("-")[1]))
        assert max(phases[1:],key=rank)=="S03-24"
        out["fresh_revisits"]=sum(v["fresh_on_repeat"] for v in final.values())
    (dest/"comparison.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(run,[(k,v["before"],v["after"],v["gained"],v["lost"],v["changed_moves"]) for k,v in pairs.items()],
          out["outcomes"],[(k,round(max(v.values()),6)) for k,v in tensor.items()],len(samples),len(set(samples)),
          out.get("fresh_revisits"))
    

if __name__=="__main__":
    for run in REFERENCES:
        compare(run)

