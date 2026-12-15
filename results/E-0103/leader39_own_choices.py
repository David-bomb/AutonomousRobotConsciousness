"""Выделить поправки хода на свободных маршрутах политики 39 по её собственным поездкам."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from early_family39 import LEADER
from frontier_data import FOLDER
from full_native_release_data import signature
from leader39_native_track import OUT as GREEDY
from leader39_recoverability import OUT as SAMPLES
from protocol import HERE, course, digest, read
from teacher_fork_probe import choose_many
from train_policy_drift import network

OUT = HERE / "leader39-own-choices"


def register():
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),weights=digest(LEADER/"weights.pt"),
        train=digest(FOLDER/"train.json"),greedy=digest(GREEDY/"result.json"),
        sampled=digest(SAMPLES/"registration.json"), design=
        "Use only first eight genuine native T=.25 attempts of the frozen online39 per training parent. For each "
        "attempt with opposite terminal success to its greedy episode find the first different command on their "
        "identical physical prefix. Replay that single observed command, then immediately return control to the "
        "same frozen greedy policy through native termination. Group identical proposals by parent, step and action. "
        "Keep all successes, null interventions and regressions. A helpful pair repairs one actual greedy failure; "
        "a protective pair demonstrates that switching harms an actual greedy success. Every resulting context "
        "was physically reached by the source from original A, with zero preceding off-policy actions. No old policy "
        "or synthesized route provides targets. Cases are train-only with confirmation trials 9-16 unused. "
        "Consider matched preparation starting from 39 if at least 50 distinct parents supply helpful pairs and "
        "at least 25 supply protective ones across at least five and four families respectively."))


@torch.inference_mode()
def trial(net,row,base,sampled):
    proposed=defaultdict(list)
    for j,r in enumerate(sampled):
        if r["success"]==base["success"]: continue
        t=next(i for i,(a,b) in enumerate(zip(r["commands"],base["commands"])) if a!=b)
        proposed[t,int(r["commands"][t])].append(j)
    if not proposed:
        return []
    env=course.CourseRide(row)
    limit=max(t for t,a in proposed)
    kept={}
    keys={}
    for i,c in enumerate(base["commands"][:limit+1]):
        if any(t==i for t,a in proposed):
            v=env.view()
            keys[i]=signature(v)
            for t,a in proposed:
                if t==i:
                    fork=deepcopy(env)
                    ended=fork.step(a)[1]
                    kept[t,a]=(fork,ended)
        assert env.step(int(c))[1]==(i+1==base["steps"])
    cache={}
    live=[k for k,(_,end) in kept.items() if not end]
    while live:
        views=[kept[k][0].view() for k in live]
        choose_many(net,views,cache)
        live=[k for k,v in zip(live,views,strict=True) if not kept[k][0].step(cache[v])[1]]
    out=[]
    for (t,a),js in sorted(proposed.items()):
        record=kept[t,a][0].record()
        assert record["commands"][:t+1]==base["commands"][:t]+str(a)
        event="unchanged" if record["success"]==base["success"] else ("helpful" if record["success"] else "protective")
        out.append(dict(step=t,from_action=int(base["commands"][t]),alternative=a,signature=keys[t],
                        sample_indices=js,event=event,record=record))
    return out


def main():
    register()
    labels=read(SAMPLES/"result.json")["labels"]
    tasks=read(FOLDER/"train.json")["native"]
    net=network(LEADER/"weights.pt")
    prior=read(GREEDY/"result.json")["budgets"]["4096"]["files"]
    files={}
    counts=Counter()
    parents=defaultdict(list)
    families=defaultdict(Counter)
    for i in range(0,len(tasks),20):
        gf=GREEDY/"4096/train"/f"{i:04d}.json"
        assert digest(gf)==prior["train/"+gf.name]
        for row,base in zip(tasks[i:i+20],read(gf),strict=True):
            if (HERE/"verified-target.json").exists(): return
            tid=row["task_id"]
            f=SAMPLES/"sampled"/(tid+".json")
            assert base["name"]==row["name"] and digest(f)==labels[tid]["tape"]
            source=read(f)[:8]
            assert sum(x["success"] for x in source)==labels[tid]["sampled_wins"]
            dest=OUT/"cases"/(tid+".json")
            if not dest.exists():
                course.register(dest,dict(task=tid,base=base,source=digest(f),choices=trial(net,row,base,source)))
            d=read(dest)
            assert d["base"]==base and d["source"]==labels[tid]["tape"]
            files[tid]=digest(dest)
            counts.update(maps=1,greedy=base["success"],proposals=len(d["choices"]))
            for event in ("helpful","protective","unchanged"):
                xs=[z for z in d["choices"] if z["event"]==event]
                counts[event]+=len(xs)
                if xs:
                    parents[event].append(tid)
                    families[event][row["family"]]+=1
                counts["resumed_commands"]+=sum(z["record"]["steps"]-z["step"] for z in xs)
    assert counts["maps"]==960 and counts["greedy"]==301
    gate=all(len(parents[k])>=n and len(families[k])>=nf for k,n,nf in (("helpful",50,5),("protective",25,4)))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
                    incoming=digest(SAMPLES/"result.json"), counts=counts,parents=parents,families=families,
                    cases=files,eligible=gate))
    print("Causal own-39 native actions",dict(counts),{k:len(v) for k,v in parents.items()},gate,flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    else: main()
