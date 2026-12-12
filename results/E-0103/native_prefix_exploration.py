"""Повторить суффикс собственной неудачи на исходных картах с сохранением памяти и запасов."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch

from achieved34_train import OUT as RUNS
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from iterated_native_data import OUT as ORIGINAL
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read

OUT=HERE/"native-prefix-exploration"
ARMS=("start","uniform","closest")
TRIALS=12


def prefixes(row,record):
    env=course.CourseRide(row)
    states={}
    for t,a in enumerate(record["commands"]):
        view=env.view()
        if view not in states:
            states[view]=(t,max(abs(view.dx),abs(view.dy)))
        assert env.step(int(a))[1]==(t+1==record["steps"])
    assert env.record()==record and not record["success"]
    return list(states.values())


@torch.inference_mode()
def simulate(net,row,selected,seeds):
    envs=[course.CourseRide(row) for _ in selected]
    for env,prefix in zip(envs,selected,strict=True):
        for a in prefix: assert not env.step(int(a))[1]
    generators=[random.Random(seed) for seed in seeds]
    live=list(range(len(envs)))
    cache={}
    while live:
        views=[envs[i].view() for i in live]
        fresh=list(dict.fromkeys(v for v in views if v not in cache))
        for j in range(0,len(fresh),32):
            part=fresh[j:j+32]
            logits=net(*batch([encode(v) for v in part],"cpu"))
            cdf=(logits/.25).softmax(1).double().cumsum(1).tolist()
            cache.update(zip(part,cdf,strict=True))
        alive=[]
        for i,v in zip(live,views,strict=True):
            u=generators[i].random()
            a=next((k for k,p in enumerate(cache[v][:-1]) if u<p),7)
            if not envs[i].step(a)[1]: alive.append(i)
        live=alive
    result=[env.record() for env in envs]
    assert all(r["commands"].startswith(prefix) and r["steps"]==len(r["commands"]) for r,prefix in zip(result,selected,strict=True))
    return result


def compare(net,row,tid,records):
    body=[prefixes(row,r) for r in records]
    rng=random.Random("E103-stubborn-prefix/"+tid)
    schedule=[]
    initial=rng.sample(range(9),9)
    for i in range(TRIALS):
        j=initial[i%9]
        values=body[j]
        min_d=min(d for t,d in values)
        best=[t for t,d in values if d<=min_d+2]
        u=rng.random()
        random_t=values[int(u*len(values))][0]
        closest=best[int(u*len(best))]
        schedule.append(dict(source=j,uniform=random_t,closest=closest))
    seeds=[f"E103-stubborn/{tid}/{i}" for i in range(TRIALS)]
    results={}
    for arm in ARMS:
        tape=["" if arm=="start" else records[k["source"]]["commands"][:k[arm]] for k in schedule]
        results[arm]=simulate(net,row,tape,seeds)
    return dict(schedule=schedule,records=results)


def main():
    torch.set_num_threads(1)
    source=read(RUNS/"result.json")
    origin=read(ORIGINAL/"banks.json")
    old=set(origin["old"]+origin["added"])
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    candidates=defaultdict(list)
    for tid,tag in source["labels"].items():
        if tid not in old and not tag["greedy"] and not tag["sampled_wins"]:
            candidates[tasks[tid]["family"]].append(tid)
    selected=[]
    for family,ids in sorted(candidates.items()):
        selected+=random.Random("E103-prefix-pilot/"+family).sample(sorted(ids),min(6,len(ids)))
    rest=sorted({t for members in candidates.values() for t in members}-set(selected))
    weight=PARENT/"weights.pt"
    spec=dict(code=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),prior=digest(ORIGINAL/"banks.json"),calibration=digest(RUNS/"result.json"),
              donor=digest(weight),pilot=selected,confirmation=rest,attempts=TRIALS,temperature=.25,
              design="Take only original released training maps absent from the archive of 655 wins and with no completion in the stronger donor's nine native calibration rides. For each of twelve new random streams compare a native start, a uniform unique public-view timestamp from one archived failed ride, and a timestamp from the same ride with public Chebyshev goal displacement within two cells of the smallest witnessed displacement. Replay every prefix from actual A with original fuel, health and memory. Then let the same frozen policy sample freely to native termination. Record whole physical commands and prefix budgets. No restart from an unearned location, resets of stock, map search or change to evaluation.",
              rule="Six candidates per available train family in the pilot. Expand to remaining qualifying geometries if either prefix arm finishes at least three new maps missed by matched fresh-start sampling. Keep all physical wins, failures and paired differences.")
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["state"])
    levels={}
    new={}
    for stage,tids in (("pilot",selected),("confirmation",rest)):
        counts={a:Counter() for a in ARMS}
        for tid in tids:
            if (HERE/"verified-target.json").exists(): return
            src=RUNS/"cases"/(tid+".json")
            assert digest(src)==source["labels"][tid]["tape"] and "train" in tasks[tid]["name"]
            path=OUT/stage/(tid+".json")
            if not path.exists():
                raw=read(src)
                course.register(path,compare(net,tasks[tid],tid,[raw["greedy"],*raw["sampled"]]))
            result=read(path)
            done0=any(r["success"] for r in result["records"]["start"])
            for arm,records in result["records"].items():
                wins=[r for r in records if r["success"]]
                c=counts[arm]
                c.update(maps=1,solved=bool(wins),wins=len(wins),only_vs_start=int(bool(wins) and not done0),
                         lost_vs_start=int(done0 and not wins),commands=sum(r["steps"] for r in records),
                         prefix_commands=sum(k[arm] for k in result["schedule"]) if arm!="start" else 0)
                for r in wins:
                    if tid not in new or (r["steps"],r["commands"])<(new[tid]["record"]["steps"],new[tid]["record"]["commands"]):
                        env=course.CourseRide(tasks[tid])
                        for j,a in enumerate(r["commands"],1): assert env.step(int(a))[1]==(j==r["steps"])
                        assert env.record()==r
                        new[tid]=dict(arm=arm,record=r)
        levels[stage]=counts
        if stage=="pilot":
            gate=max(counts[a]["only_vs_start"] for a in ("closest","uniform"))>=3
            course.register(OUT/"pilot.json",dict(stats=counts,extend=gate))
            print("Stubborn native prefix pilot",counts,gate,flush=True)
            if not gate: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),stats=levels,new_native=new))
    print("New physically solved original train maps",len(new),flush=True)


if __name__=="__main__":
    main()
