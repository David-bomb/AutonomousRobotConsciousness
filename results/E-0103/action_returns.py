"""Оценить исход каждой из восьми первых команд при продолжении замороженной политикой."""
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from achieved_inventory import OUT as MAPS, SOURCE
from frontier_data import FOLDER
from policy_impl import Navigator, batch, encode
from protocol import DONORS, HERE, course, digest, read

OUT=HERE/"action-returns"
REPEATS=4


def cases(width):
    natives={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    additions=read(MAPS/"train.json")
    provenance=read(MAPS/"sources.json")
    with_goals=defaultdict(dict)
    for band,pool in additions.items():
        for r in pool:
            with_goals[provenance[r["task_id"]]["task"]][band]=r
    available=defaultdict(list)
    for tid,choices in with_goals.items():
        if "d16" in choices and "d32" in choices:
            available[natives[tid]["family"]].append(tid)
    parents=[]
    for family,ids in sorted(available.items()):
        # A fixed permutation produces nested populations for independent budgets.
        ordered=random.Random("E103-all-actions/"+family).sample(sorted(ids),len(ids))
        parents.extend((i,tid) for i,tid in enumerate(ordered[:width]))
    groups={}
    keys={tid for i,tid in parents}
    with (HERE/"runs"/SOURCE/"groups.jsonl").open(encoding="utf-8") as file:
        for line in file:
            g=json.loads(line)
            if g["task"] in keys and g["task"] not in groups:
                groups[g["task"]]=g
    items=[]
    for i,tid in parents:
        rng=random.Random("E103-all-actions-prefix/"+tid)
        row=natives[tid]
        shorter=with_goals[tid][("d16","d32")[i%2]]
        j=rng.randrange(4)
        rec=groups[tid]["rides"][j]
        # Original behavior provides only a visited prefix. Match the physical
        # prefix time in the two tasks and stop before either reaches its goal.
        depth=rng.choice((0,2,4,8,12))
        prefix=""
        a,b=course.CourseRide(row),course.CourseRide(shorter)
        for move in rec["commands"][:depth]:
            done_a=a.step(int(move))[1]
            done_b=b.step(int(move))[1]
            if done_a or done_b:
                break
            prefix+=move
        for tag,r in (("native",row),("achieved",shorter)):
            assert "train" in r["name"]
            items.append((r,dict(id=r["task_id"],parent=tid,prefix=prefix,source_group=groups[tid]["group"],source_ride=j,
                                 family=r["family"],kind=tag)))
    return items


@torch.inference_mode()
def evaluate(net,row,case,repeats,seed,device):
    envs=[course.CourseRide(row) for _ in range(8*repeats)]
    for env in envs:
        for move in case["prefix"]:
            assert not env.step(int(move))[1]
    root=envs[0].view()
    assert all(r.view()==root for r in envs)
    cache={}
    def store(views):
        fresh=list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            raw=net(*batch([encode(v) for v in fresh],device))
            logp=(raw/.25).log_softmax(1)
            cdfs=logp.exp().double().cumsum(1).cpu().tolist()
            cache.update(zip(fresh,cdfs,strict=True))
            return logp
    initial=store([root])[0].cpu().tolist()
    active=[i for i,env in enumerate(envs) if not env.step(i%8)[1]]
    generators=[random.Random(f"{seed}/{case['id']}/{j}") for j in range(repeats)]
    while active:
        # The same uniform at suffix step t for each first action, independent
        # across replicate numbers. The actor always uses its own blind view.
        uniform=[g.random() for g in generators]
        views=[envs[i].view() for i in active]
        store(views)
        nxt=[]
        for i,v in zip(active,views,strict=True):
            u=uniform[i//8]
            a=next((k for k,p in enumerate(cache[v][:-1]) if u<p),7)
            if not envs[i].step(a)[1]:
                nxt.append(i)
        active=nxt
    records=[env.record() for env in envs]
    d=len(case["prefix"])
    assert all(r["commands"][:d]==case["prefix"] and int(r["commands"][d])==i%8 and r["steps"]==len(r["commands"]) for i,r in enumerate(records))
    return initial,records


def diagnose():
    torch.set_num_threads(1)
    items=cases(6)
    assert len(items)==120
    course.register(OUT/"probe-registration.json",dict(cases=[c for r,c in items],data=digest(MAPS/"train.json"),donor=digest(DONORS["grpo"]),
                    repeats=REPEATS,temperature=.25,seed=103222,script=digest(Path(__file__)),
                    decision="Choose the highest mean native return among the eight first commands on two suffix seeds, break ties by donor probability. Compare to the donor greedy action on the other two independent suffix seeds, then swap halves. Authorize a separate CUDA all-action GRPO adaptation only if across the two folds both mean return and finish count improve."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cpu",weights_only=True)["state"])
    counts=defaultdict(lambda:defaultdict(float))
    for row,case in items:
        file=OUT/"probe"/(case["id"]+".json")
        if not file.exists():
            old,records=evaluate(net,row,case,REPEATS,103222,"cpu")
            course.register(file,dict(case=case,old_logp=old,records=records))
        d=read(file)
        old=np.asarray(d["old_logp"])
        rewards=np.array([r["actual_return"] for r in d["records"]]).reshape(REPEATS,8)
        greedy=int(old.argmax())
        stats=counts[case["kind"]]
        stats["states"]+=1
        stats["rides"]+=len(d["records"])
        stats["commands"]+=sum(r["steps"] for r in d["records"])
        for train,test in ((rewards[:2],rewards[2:]),(rewards[2:],rewards[:2])):
            means=train.mean(0)
            winner=max(range(8),key=lambda i:(means[i],old[i]))
            stats["changed"]+=int(greedy!=winner)
            stats["comparisons"]+=len(test)
            stats["selected_wins"]+=int((test[:,winner]>0).sum())
            stats["old_wins"]+=int((test[:,greedy]>0).sum())
            stats["selected_returns"]+=float(test[:,winner].sum())
            stats["old_returns"]+=float(test[:,greedy].sum())
    gate=all(sum(c["selected_"+k]-c["old_"+k] for c in counts.values())>0 for k in ("wins","returns"))
    course.register(OUT/"probe-result.json",dict(registration=digest(OUT/"probe-registration.json"),by_kind=counts,gate=gate))
    print({k:dict(v) for k,v in counts.items()},"gate",gate,flush=True)


if __name__=="__main__":
    diagnose()
