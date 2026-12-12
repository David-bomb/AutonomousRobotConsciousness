"""Случайная и адресная подача одного набора учебных задач при одном GRPO и награде."""
from collections import defaultdict
import json
import random
from unittest.mock import patch

import torch

from retry_candidates import OUT, FOLDER
from protocol import HERE, SEED, SHORT, LONG, Schedule, course, digest, read
from family_report import publish
from measure import event, initialize
from night import key, run, verify_candidate

BUDGETS=(SHORT,2*SHORT,LONG,2*LONG)
VARIANTS=("retry-uniform","retry-greedy")


class RetrySchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        labels=read(OUT/"candidates.json")["labels"]
        self.family={r["task_id"]:r["family"] for band in ("d2","d4","d8","d16","d32","native")
                     for r in pools[band] if r["task_id"] in labels}
        assert len(self.family)==720
        self.choices={"background":self.by_family(sorted(self.family))}
        self.rng_select=random.Random(f"E103-greedy-retry/{seed}")
        self.decks={}
        self.family_decks={}
        self.decision=None

    def by_family(self,keys):
        choices=defaultdict(list)
        for task in keys:
            choices[self.family[task]].append(task)
        return dict(choices)

    def begin_block(self,cfg):
        if self.decision==cfg["selection_sha"]:
            return
        selection=OUT/"decisions"/cfg["selection_file"]
        assert digest(selection)==cfg["selection_sha"]
        self.choices["targeted"]=self.by_family(read(selection)["eligible"])
        self.variant=cfg["course"]
        self.decision=cfg["selection_sha"]
        self.decks={k:v for k,v in self.decks.items() if k[0]!="targeted"}
        self.family_decks.pop("targeted",None)

    def draw(self,kind):
        choices=self.choices[kind]
        if not self.family_decks.get(kind):
            families=sorted(choices)
            self.family_decks[kind]=self.rng_select.sample(families,len(families))
        family=self.family_decks[kind].pop()
        k=kind,family
        if not self.decks.get(k):
            self.decks[k]=self.rng_select.sample(choices[family],len(choices[family]))
        return self.decks[k].pop(),kind

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot==9 and self.weak:
            task=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(task)
            return task,"retry"
        if slot==8:
            kind=str(1+turn//10%5)
            if not self.draws.get(kind):
                self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
            return self.draws[kind].pop(),kind
        if slot<6 and self.variant=="retry-greedy" and self.choices["targeted"]:
            return self.draw("targeted")
        return self.draw("background")


def assess_training(folder, cfg, tasks):
    weights=folder/"weights.pt"
    target=folder/"train-720"
    if not (target/"result.json").exists():
        learner=initialize("grpo",cfg["seed"])
        learner.net.load_state_dict(torch.load(weights,weights_only=True,map_location="cuda")["state"])
        with patch.object(course,"note",event):
            course.evaluate(learner.net,list(tasks.values()),target,weights)
    plan=read(target/"plan.json")
    rides=read(target/"rides.json")
    by_name={r["name"]:tid for tid,r in tasks.items()}
    assert plan["weights"]==digest(weights) and plan["greedy"] and set(plan["ids"])==set(by_name)
    assert len(rides)==len(by_name)==720 and {r["name"] for r in rides}==set(by_name)
    return {by_name[r["name"]] for r in rides if r["status"]!="SUCCESS"}


def run_pair(seed,stop_budget,bank,rows,tasks,labels):
    prior={v:{k for k,c in labels.items() if c!="greedy_success"} for v in VARIANTS}
    seen_win={v:{k for k,c in labels.items() if c in ("sample_025","only_050")} for v in VARIANTS}
    history=[]
    for budget in BUDGETS:
        pair={}
        for variant in VARIANTS:
            selection=OUT/"decisions"/f"{variant}-s{seed}-{budget}.json"
            eligible=sorted(prior[variant] & seen_win[variant])
            course.register(selection,dict(eligible=eligible,failed_greedy=len(prior[variant]),seed=seed,budget=budget,
                                           labels=digest(OUT/"candidates.json")))
            cfg=dict(method="grpo",group=4,origin="grpo",seed=seed,course=variant,budget=budget,
                     family_bank=digest(FOLDER/"train.json"),selection_file=selection.name,selection_sha=digest(selection))
            summary=run(cfg,bank,rows,RetrySchedule)
            pair[variant]=summary["dev"]
            if summary["dev"]>=50:
                verify_candidate(cfg,summary)
                publish()
                return history
            folder=HERE/"runs"/key(cfg)/str(budget)
            prior[variant]=assess_training(folder,cfg,tasks)
            with (folder.parent/"groups.jsonl").open(encoding="utf-8") as tape:
                for line in tape:
                    data=json.loads(line)
                    if data["task"] in tasks and data["wins"]:
                        seen_win[variant].add(data["task"])
                    if data["commands"]>=summary["commands"]:
                        break
            publish()
        history.append(dict(budget=budget,**pair))
        if budget==stop_budget:
            break
    return history


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (FOLDER/"complete.json").exists()
    calibration=read(OUT/"candidates.json")
    assert calibration["registration"]==digest(OUT/"registration.json")
    reg=read(OUT/"registration.json")
    assert reg["train"]==digest(FOLDER/"train.json")
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    labels=calibration["labels"]
    tasks={k:rows[k] for k in labels}
    assert len(tasks)==720 and all("train" in r["name"] for r in tasks.values())
    course.register(OUT/"training-registration.json",dict(source=digest(OUT/"candidates.json"),seed=SEED,group=4,
        budgets=BUDGETS,variants=VARIANTS,origin="E-0102 GRPO",temperature=.25,lr=.0001,device="cuda",
        rule="six of ten starts from greedy train failures with a witnessed sampled finish; paired uniform arm",
        repeat="same budgets on second seed through best targeted score if greater than donor 23 and paired control",
        modules={n:digest(HERE/n) for n in ("retry_course.py","night.py","objectives.py","family_report.py")}))
    first=run_pair(SEED,BUDGETS[-1],bank,rows,tasks,labels)
    if (HERE/"verified-target.json").exists():
        return
    better=[s for s in first if s["retry-greedy"]>max(23,s["retry-uniform"])]
    second=[]
    if better:
        winner=max(better,key=lambda r:(r["retry-greedy"],-r["budget"]))
        second=run_pair(SEED+1,winner["budget"],bank,rows,tasks,labels)
    course.register(OUT/"complete.json",dict(first=first,second=second))


if __name__=="__main__":
    from retry_course import main as run_retry
    run_retry()
