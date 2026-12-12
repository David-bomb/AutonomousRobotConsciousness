"""После наблюдаемого затруднения измерить исход при нескольких последовательных ходах из той же политики."""
from collections import Counter
from pathlib import Path
import random

import torch

from frontier_data import FOLDER
from one_move_probe import OUT as SINGLE
from policy_impl import Navigator, batch, encode
from protocol import HERE, SEED, course, digest, read

OUT=HERE/"burst-probe"
HORIZONS=(1,4,16,None)
N=8


@torch.inference_mode()
def trial(net,row,moves,start,horizon,index,cache):
    envs=[course.CourseRide(row) for _ in range(N)]
    gen=[random.Random(f"E103-stochastic-burst/{index}/{j}") for j in range(N)]
    for r in envs:
        for a in moves[:start]:
            assert not r.step(int(a))[1]
    active=list(range(N))
    t=0
    while active:
        views=[envs[i].view() for i in active]
        fresh=list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            logits=net(*batch([encode(v) for v in fresh],"cpu"))
            greedy=logits.argmax(1).tolist()
            cdfs=(logits/.25).softmax(1).double().cumsum(1).tolist()
            cache.update((v,(g,c)) for v,g,c in zip(fresh,greedy,cdfs,strict=True))
        next_active=[]
        for i,v in zip(active,views,strict=True):
            g,cdf=cache[v]
            if horizon is None or t<horizon:
                u=gen[i].random()
                a=next((k for k,p in enumerate(cdf[:-1]) if u<p),7)
            else:
                a=g
            if not envs[i].step(a)[1]:
                next_active.append(i)
        active=next_active
        t+=1
    return [e.record() for e in envs]


def main():
    torch.set_num_threads(1)
    source=read(SINGLE/"registration.json")
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    donor=HERE/"baselines"/f"grpo-{SEED}"
    originals={r["name"]:r for r in read(donor/"parent-train/rides.json")}
    weights=donor/"weights.pt"
    assert digest(weights)==source["weights"]
    course.register(OUT/"registration.json",dict(source=digest(SINGLE/"registration.json"),script=digest(Path(__file__)),
        weights=digest(weights),temperature=.25,horizons=HORIZONS,repeats=N,
        rule="Same 94 failed original train starts. Earliest observed previous bump or repeated blind view, fallback at initial state. For first H actions sample same frozen policy, then greedy. Identical per-ride uniforms across all four interventions; no weight updates."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    totals={}
    by_case={}
    for index,tid in enumerate(source["ids"]):
        row=rows[tid]
        rec=originals[row["name"]]
        assert not rec["success"] and "train" in row["name"]
        shifts=read(SINGLE/"records"/(tid+".json"))["triggers"]
        start=min((t for k,t in shifts.items() if k!="start"),default=0)
        file=OUT/"records"/(tid+".json")
        if not file.exists():
            cache={}
            result={str(h):trial(net,row,rec["commands"],start,h,index,cache) for h in HORIZONS}
            for h in HORIZONS[:-1]:
                for early,full in zip(result[str(h)],result["None"],strict=True):
                    assert early["commands"][:start+h]==full["commands"][:start+h]
            course.register(file,dict(task=tid,trigger=start,records=result))
        records=read(file)["records"]
        summary={}
        for key,rides in records.items():
            wins=sum(r["status"]=="SUCCESS" for r in rides)
            totals.setdefault(key,Counter()).update(maps=1,maps_with_finish=int(wins>0),wins=wins,
                            rides=len(rides),commands=sum(r["steps"] for r in rides))
            summary[key]=wins
        by_case[tid]=summary
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,by_case=by_case))
    print(totals,flush=True)


if __name__=="__main__":
    main()
