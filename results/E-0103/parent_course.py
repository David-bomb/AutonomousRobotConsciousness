"""Независимый фронтир для каждой геометрии, с контролем на том же банке из 720 задач."""
from collections import Counter
import random

import torch

from family_report import publish
from frontier import probes
from frontier_data import BANDS, FOLDER
from measure import event
from night import key, run, verify_candidate
from parent_tasks import OUT
from policy_impl import Navigator
from protocol import HERE, SEED, Schedule, course, digest, read
from retry_course import BUDGETS
from unittest.mock import patch

VARIANTS=("parent-uniform","parent-frontier")


def first_unfinished(flags):
    return next((i for i,finished in enumerate(flags) if not finished),len(flags)-1)


class ParentSchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        selected=read(OUT/"tasks.json")["selected"]
        self.tasks={r["parent"]:r["tasks"] for group in selected.values() for r in group}
        self.by_family={f:[r["parent"] for r in group] for f,group in selected.items()}
        self.map_rng=random.Random(f"E103-parents/{seed}")
        self.band_rng=random.Random(f"E103-parents-bands/{seed}")
        self.family_deck=[]
        self.map_decks={}
        self.band_decks={}

    def begin_block(self,cfg):
        decision=OUT/"decisions"/cfg["levels_file"]
        assert digest(decision)==cfg["levels_sha"]
        self.levels=read(decision)["first_unfinished"]
        assert self.levels.keys()==self.tasks.keys()
        self.adaptive=cfg["course"]=="parent-frontier"

    def parent(self):
        if not self.family_deck:
            self.family_deck=self.map_rng.sample(sorted(self.by_family),len(self.by_family))
        family=self.family_deck.pop()
        if not self.map_decks.get(family):
            self.map_decks[family]=self.map_rng.sample(self.by_family[family],len(self.by_family[family]))
        return self.map_decks[family].pop()

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot==9 and self.weak:
            task=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(task)
            return task,"retry"
        if slot==8:
            kind=str(1+(turn//10)%5)
            if not self.draws.get(kind):
                self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
            return self.draws[kind].pop(),kind
        parent=self.parent()
        if slot==6:
            level=turn//10%3
        elif slot>=7:
            level=len(BANDS)-1
        elif self.adaptive:
            level=self.levels[parent]
        else:
            if not self.band_decks.get(parent):
                self.band_decks[parent]=self.band_rng.sample(range(len(BANDS)),len(BANDS))
            level=self.band_decks[parent].pop()
        return self.tasks[parent][level],BANDS[level]


def assess(folder,selected,rows):
    target=folder/"parent-train"
    weights=folder/"weights.pt"
    tasks=[rows[tid] for group in selected.values() for p in group for tid in p["tasks"]]
    if not (target/"result.json").exists():
        net=Navigator().cuda().eval()
        net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
        with torch.inference_mode(),patch.object(course,"note",event):
            course.evaluate(net,tasks,target,weights)
    tape=read(target/"rides.json")
    won={r["name"]:r["status"]=="SUCCESS" for r in tape}
    assert len(tape)==len(won)==len(tasks)==720 and {r["name"] for r in tasks}==won.keys()
    assert read(target/"plan.json")["weights"]==digest(weights)
    levels={}
    for group in selected.values():
        for case in group:
            flags=[won[rows[t]["name"]] for t in case["tasks"]]
            levels[case["parent"]]=first_unfinished(flags)
    return dict(first_unfinished=levels,by_level=Counter(BANDS[i] for i in levels.values()),
                wins=sum(won.values()),tape=digest(target/"rides.json"),weights=digest(weights))


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"anchored-grpo/complete.json").exists()
    check=read(OUT/"check.json")
    assert check["driver"]==digest(HERE/"parent_course.py") and check["tasks"]==digest(OUT/"tasks.json")
    reg=dict(seed=SEED,origin="E-0102 GRPO",group=4,lr=.0001,T=.25,epochs=2,device="cuda",loss="GRPO",
             variants=VARIANTS,first=BUDGETS[:3],extra="if above 24 and paired control at same budget, extend/repeat on seed+1",
             selection="uniform six bands per parent vs first failed greedy band per parent; 6 of 10 slots, 1 short review, 1 native, 1 former skill, 1 exact failed retry",
             source=check["tasks"],train=digest(FOLDER/"train.json"),probe=digest(FOLDER/"probe.json"),
             code={f:digest(HERE/f) for f in ("parent_course.py","night.py","objectives.py","measure.py")})
    course.register(OUT/"registration.json",reg)
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    selected=read(OUT/"tasks.json")["selected"]
    held=read(FOLDER/"probe.json")
    baseline=HERE/"baselines"/f"grpo-{SEED}"
    initial=assess(baseline,selected,rows)
    results=[]
    def pair(seed,budget):
        index=BUDGETS.index(budget)
        scores={}
        for variant in VARIANTS:
            cfg=dict(method="grpo",group=4,origin="grpo",seed=seed,course=variant,budget=budget,family_bank=reg["train"])
            branch=HERE/"runs"/key(cfg)
            decision=initial if index==0 else assess(branch/str(BUDGETS[index-1]),selected,rows)
            file=OUT/"decisions"/f"{variant}-{seed}-{budget}.json"
            course.register(file,decision)
            cfg.update(levels_file=file.name,levels_sha=digest(file),parent_bank=reg["source"])
            point=run(cfg,bank,rows,ParentSchedule)
            if point["dev"]>=50:
                verify_candidate(cfg,point)
                publish()
                return
            folder=branch/str(budget)
            assess(folder,selected,rows)
            probes(folder,folder/"weights.pt",held)
            publish()
            scores[variant]=point["dev"]
        results.append(dict(seed=seed,budget=budget,**scores))
    for b in BUDGETS[:3]:
        pair(SEED,b)
        if (HERE/"verified-target.json").exists():
            return
    def better(r):
        return r["parent-frontier"]>max(24,r["parent-uniform"])
    if any(better(r) for r in results):
        pair(SEED,BUDGETS[-1])
        if (HERE/"verified-target.json").exists():
            return
        best=max((r for r in results if better(r)),key=lambda r:(r["parent-frontier"],-r["budget"]))
        for b in BUDGETS:
            pair(SEED+1,b)
            if (HERE/"verified-target.json").exists():
                return
            if b==best["budget"]:
                break
    course.register(OUT/"complete.json",dict(comparisons=results))


if __name__=="__main__":
    from parent_course import main as execute_main
    execute_main()
