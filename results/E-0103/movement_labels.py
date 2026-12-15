"""Оценить только на train, какую долю отказов объясняют наблюдавшиеся бесполезные команды."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
import torch

from frontier_data import FOLDER
from leader_frontier import ACTOR, OUT as SOURCE
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read

OUT=HERE/"observed-movement"


def window_id(window):
    return sum(int(c in "#?")<<i for i,c in enumerate("".join(window)))


def table(tasks,ids,labels):
    trials=defaultdict(Counter)
    contributors=defaultdict(set)
    overall=Counter()
    for tid in ids:
        path=SOURCE/"calibration"/(tid+".json")
        assert labels[tid]["tape"]==digest(path)
        d=read(path)
        for rec in [d["greedy"],*d["sampled"]]:
            env=course.CourseRide(tasks[tid])
            for j,c in enumerate(rec["commands"],1):
                view=env.view()
                a=int(c)
                key=(window_id(view.window),a)
                end=env.step(a)[1]
                moved=env.view().position!=view.position
                assert end==(j==rec["steps"])
                trials[key]["move" if moved else "bump"]+=1
                contributors[key].add(tid)
            assert env.record()==rec
            overall.update(rides=1,commands=rec["steps"],bumps=rec["bumps"])
    ruled=[]
    conflicts=0
    for (w,a),count in sorted(trials.items()):
        if count["move"] and count["bump"]: conflicts+=1
        if count["bump"]>=4 and not count["move"] and len(contributors[(w,a)])>=2:
            ruled.append([w,a])
    return dict(observed=[dict(window=w,action=a,move=c["move"],bump=c["bump"],maps=len(contributors[(w,a)]))
                         for (w,a),c in sorted(trials.items())],excluded=ruled,conflicts=conflicts,totals=overall)


@torch.inference_mode()
def trial(net,row,baseline,excluded):
    env=course.CourseRide(row)
    cache={}
    first=None
    interventions=0
    while True:
        v=env.view()
        if v not in cache:
            logits=net(*batch([encode(v)],"cpu"))[0]
            old=int(logits.argmax())
            blocked=excluded.get(window_id(v.window),set())
            options=[a for a in range(8) if a not in blocked]
            action=max(options,key=lambda a:float(logits[a])) if old in blocked and options else old
            cache[v]=(old,action)
        old,action=cache[v]
        t=env.env.steps
        if first is None:
            assert old==int(baseline["commands"][t])
            if old!=action:
                # Direct native fork only checks that the proposed rule correctly identified an immobile original action.
                fork=course.CourseRide(row)
                for c in baseline["commands"][:t]: assert not fork.step(int(c))[1]
                assert fork.view()==v
                fork.step(old)
                first=dict(index=t,original=old,replacement=action,original_moved=fork.view().position!=v.position)
        interventions+=int(old!=action)
        if env.step(action)[1]: break
    record=env.record()
    if first is None: assert record==baseline
    return dict(record=record,first=first,interventions=interventions)


def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    old=read(HERE/"module-merge/registration.json")["split"]
    panels=old["fit"]+old["selection"]
    remaining=set(tasks)-set(panels)
    fit=[]
    for family in sorted({r["family"] for r in tasks.values()}):
        opts=sorted(t for t in remaining if tasks[t]["family"]==family)
        fit+=random.Random("E103-movement-train/"+family).sample(opts,48)
    assert len(set(fit))==480 and len(set(panels))==240 and set(fit).isdisjoint(panels)
    source=read(SOURCE/"calibration-result.json")
    weights=ACTOR/"weights.pt"
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
        calibration=digest(SOURCE/"calibration-result.json"),weights=digest(weights),fit=fit,panels=old,
        design="Learn a table only from executed native commands in the 1+8 frozen GRPO28 calibration traces of 480 training maps. Key is the public 3x3 window's wall/unknown pattern and a command. An action is marked immobile only with >=4 actual bumps, >=2 different source maps and zero actual moves. No lookahead for selection. On each of two disjoint 120-map training panels compare the ordinary donor greedy ride to its highest-probability action not empirically marked immobile. If every action is marked keep the donor choice. Physically check the original command at each first discrepancy.",
        rule="If both independent panels improve net finishes by >=3 and the second improves at least five previously failed maps, prepare a single standard Navigator to internalize these observed transitions. Diagnostic table use is restricted to training; single-view ordinary greedy policy only on dev."))
    tab=OUT/"table.json"
    if not tab.exists(): course.register(tab,table(tasks,fit,source["labels"]))
    data=read(tab)
    excluded=defaultdict(set)
    for w,a in data["excluded"]: excluded[w].add(a)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    stages={}
    for label,ids in old.items():
        counts=Counter()
        for tid in ids:
            if (HERE/"verified-target.json").exists(): return
            row=tasks[tid]
            path=SOURCE/"calibration"/(tid+".json")
            assert digest(path)==source["labels"][tid]["tape"] and "train" in row["name"]
            base=read(path)["greedy"]
            target=OUT/label/(tid+".json")
            if not target.exists(): course.register(target,trial(net,row,base,excluded))
            d=read(target)
            altered=d["record"]
            a,b=bool(base["success"]),bool(altered["success"])
            counts.update(maps=1,base=int(a),filtered=int(b),rescued=int(b and not a),lost=int(a and not b),
                          net=int(b)-int(a),changed=int(d["first"] is not None),interventions=d["interventions"],
                          wrong_movement=int(d["first"] is not None and d["first"]["original_moved"]),
                          base_bumps=base["bumps"],filtered_bumps=altered["bumps"],commands=altered["steps"])
        stages[label]=counts
        print("Observed movement",label,dict(counts),flush=True)
    gate=all(c["net"]>=3 for c in stages.values()) and stages["selection"]["rescued"]>=5
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),table=digest(tab),
                    stats=stages,excluded=len(data["excluded"]),eligible=gate))


if __name__=="__main__":
    main()
