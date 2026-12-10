"""Подбор дистанции каждой учебной карты по ранее полученным возвратам GRPO."""
from collections import Counter, defaultdict
from pathlib import Path
from course import (HERE,CourseDeck,assess_rows,bank,digest,evaluate,learner_for,lines,
                    read,register,save,short_map,train,trainer)
from families import collect_bank,service_example

BANDS=(2,4,8,16,32,64)
EXPANSION = dict(sizes=[100, 200], min_advanced_maps=50, max_blocks_at_initial_size=3)


def next_size(size, decisions, blocks, rule):
    initial, expanded = rule["sizes"]
    advanced = sum(item["after"] > item["before"] for item in decisions)
    if size == initial and (advanced >= rule["min_advanced_maps"] or blocks >= rule["max_blocks_at_initial_size"]):
        return expanded
    return size


def main():
    root=HERE/"grpo-adaptive-distance"
    if (root/"result.json").exists():
        return
    options=[read(HERE/f"grpo-mixed-{lr}"/"result.json") for lr in ("normal","low")]
    parent=min(options,key=lambda r:(-r["score"],r["collisions"]))
    source=(HERE/parent["weights"]).parent
    register(root/"config.json",dict(code=digest(Path(__file__)),parent=parent["weights"],weights=parent["sha256"],
        lr=.0001,bands=list(BANDS),initial_band=8,rule="p>=.75 advance, p<=.25 retreat, otherwise repeat",
        **EXPANSION,max_teaching_blocks=6,
        final_original=900,group=4,service_slots="2 of each 10 teaching groups"))
    learner=learner_for("grpo",.0001)
    trainer.restore(source/"state.pt.gz",learner)
    for group in learner.optim.param_groups:
        group["lr"]=.0001
    bank_real=collect_bank()
    levels=defaultdict(lambda:2)
    weak={}
    rule=read(root/"config.json")
    size=rule["sizes"][0]
    use_count=0
    for step in range(1,8):
        folder=root/f"b{step:03}"
        prefix=bank_real[:size]
        selected=[]
        for r in prefix:
            radius=BANDS[levels[r["name"]]]
            if radius>=r["shortest"] and levels[r["name"]]>=3:
                task=r
            else:
                task=short_map(r,101976,radius) or r
            selected.append(task)
        if step==7:
            current,review,extra=bank("train"),[],selected
        else:
            service=[v for j,row in enumerate(prefix) if
                     (v:=service_example(row,("F","R")[(j//10+j%10)%2],101977))]
            current,review,extra=selected,prefix,service
        register(folder/"current-maps.json",current)
        weak=train(learner,current,review,extra,weak,folder,101970+step,"grpo")
        weights=folder/"weights.pt"
        stage=evaluate(learner.net,[r for r in bank("stage") if r["stage"]==6],folder/"stage",weights)
        if step<7:
            outcomes=defaultdict(list)
            for ride in lines(folder/"train.jsonl"):
                outcomes[ride["name"]].append(ride["success"])
            decisions=[]
            for r,task in zip(prefix,selected):
                samples=outcomes[task["name"]]
                p=sum(samples)/len(samples)
                name=r["name"]
                before=levels[name]
                if p>=.75:
                    levels[name]=min(len(BANDS)-1,before+1)
                elif p<=.25:
                    levels[name]=max(0,before-1)
                decisions.append(dict(name=name,task=task["name"],draws=len(samples),wins=sum(samples),
                                      before=BANDS[before],after=BANDS[levels[name]]))
            save(folder/"map-decisions.json",decisions)
            use_count+=1
            size=next_size(size,decisions,use_count,rule)
        print("grpo-distance",step,stage["successes"],dict(Counter(levels.values())),flush=True)
    dev=evaluate(learner.net,assess_rows("dev"),root/"dev",weights)
    save(root/"result.json",dict(eligible=True,score=dev["successes"],collisions=dev["bump_rate"],
        blocks=7,weights=weights.relative_to(HERE).as_posix(),sha256=digest(weights)))


if __name__=="__main__":
    main()
