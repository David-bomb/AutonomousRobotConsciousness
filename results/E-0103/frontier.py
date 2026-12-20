"""Парное сравнение расписаний для настоящих семейств лабиринтов после приоритетных опытов."""
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import random

from frontier_data import BANDS, FOLDER
from protocol import HERE, SEED, SHORT, Schedule, course, digest, read
from measure import event, initialize
from night import key, run, verify_candidate
from family_report import publish
import torch

WIDTHS = (1,5,10,20,50,70,96)
BLOCKS = tuple(SHORT*i for i in range(1,17))
NAMES = ("family-fixed","family-frontier")


class FamilySchedule(Schedule):
    def __init__(self, pools, seed):
        super().__init__(pools,seed)
        index = {}
        for band in BANDS:
            by_family = defaultdict(list)
            for row in pools[band]:
                by_family[row["family"]].append(row["task_id"])
            index[band] = dict(by_family)
        self.index=index
        self.families=sorted(index["native"])
        self.randomizer=random.Random(f"E103-frontier/{seed}")
        self.decks={}
        self.family_decks={}

    def begin_block(self,cfg):
        self.variant=cfg["course"]
        self.level=cfg["level"]
        self.width=cfg["per_family"]

    def draw_family(self,band,width):
        if not self.family_decks.get(band):
            self.family_decks[band]=self.randomizer.sample(self.families,len(self.families))
        family=self.family_decks[band].pop()
        k=(band,family,width)
        if not self.decks.get(k):
            pool=self.index[band][family][:width]
            self.decks[k]=self.randomizer.sample(pool,len(pool))
        return self.decks[k].pop(),band

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot==9 and self.weak:
            key=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(key)
            return key,"retry"
        if slot==8:
            kind=str(1+(turn//10)%5)
            if not self.draws.get(kind):
                self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
            return self.draws[kind].pop(),kind
        if slot==7:
            return self.draw_family("native",96)
        if self.variant=="family-fixed":
            band=self.randomizer.choice(BANDS)
            width=96
        else:
            # Two of seven core slots rehearse an easier band when it exists.
            level=self.level
            if level and slot in (0,4):
                level=self.randomizer.randrange(level)
            band=BANDS[level]
            width=self.width
        return self.draw_family(band,width)


def decision(scores, previous=None):
    if previous is None:
        level=next((i for i,band in enumerate(BANDS) if scores[band]["rate"]<.75),len(BANDS)-1)
        return level,1
    level,width=previous
    lost=next((i for i in range(level) if scores[BANDS[i]]["rate"] < .60),None)
    if lost is not None:
        return lost,width
    if scores[BANDS[level]]["rate"]>=.75 and level<len(BANDS)-1:
        return level+1,1
    return level,WIDTHS[min(len(WIDTHS)-1,WIDTHS.index(width)+1)]


def checked_probes(folder,weights):
    """Rebuild the rank inputs from each probe tape without running the network."""
    bank=FOLDER/"probe.json"
    bank_hash=digest(bank)
    if bank_hash!=read(FOLDER/"check.json")["probe"]:
        raise ValueError("Changed frontier probe bank")
    rows=read(bank)
    receipt=read(folder/"frontier-probe.json")
    frozen=digest(weights)
    scores={}
    for band in BANDS:
        dest=folder/"frontier-probe"/band
        tasks={row["name"]:row for row in rows[band]}
        records=read(dest/"rides.json")
        plan=read(dest/"plan.json")
        if (plan["weights"]!=frozen or plan["greedy"] is not True
                or len(records)!=len(rows[band]) or len(tasks)!=len(records) or len(plan["ids"])!=len(tasks)
                or set(plan["ids"])!=tasks.keys() or {r["name"] for r in records}!=tasks.keys()):
            raise ValueError(f"Invalid probe plan or coverage in {dest}")
        for ride in records:
            course.check_ride(ride,tasks[ride["name"]],training=True)
        wins=sum(r["status"]=="SUCCESS" for r in records)
        scores[band]=dict(wins=wins,n=len(records),rate=wins/len(records))
    if receipt!=dict(weights=frozen,probe=bank_hash,scores=scores):
        raise ValueError(f"Changed probe results in {folder}")
    return scores


def probes(folder,weights,rows):
    receipt=folder/"frontier-probe.json"
    if receipt.exists():
        return checked_probes(folder,weights)
    learner=initialize("grpo",SEED)
    learner.net.load_state_dict(torch.load(weights,weights_only=True,map_location="cuda")["state"])
    scores={}
    with patch.object(course,"note",event):
        for band in BANDS:
            target=folder/"frontier-probe"/band
            course.evaluate(learner.net,rows[band],target,weights)
            rides=read(target/"rides.json")
            assert len(rides)==len(rows[band]) and {r["name"] for r in rides}=={r["name"] for r in rows[band]}
            wins=sum(r["status"]=="SUCCESS" for r in rides)
            scores[band]=dict(wins=wins,n=len(rides),rate=wins/len(rides))
    course.register(receipt,dict(weights=digest(weights),probe=digest(FOLDER/"probe.json"),scores=scores))
    return scores


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"extension-complete.json").exists()
    audit=read(FOLDER/"check.json")
    assert audit["train"]==digest(FOLDER/"train.json") and audit["probe"]==digest(FOLDER/"probe.json")
    assert audit["historical"]==digest(HERE/"train-pools.json")
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    probe=read(FOLDER/"probe.json")
    assert not {r["task_id"] for v in probe.values() for r in v}.intersection(rows)
    course.register(FOLDER/"registration.json",dict(runs=NAMES,budgets=BLOCKS,group=4,origin="grpo",seed=SEED,
        curriculum_threshold=.75,retention=.60,widths=WIDTHS,train=audit["train"],probe=audit["probe"],
        reward="E-0102",device="cuda",method="grpo",temperature=.25,lr=.0001,epochs=2,
        sources={f:digest(HERE/f) for f in ("night.py","frontier.py","frontier_data.py","objectives.py","measure.py","family_report.py")}))
    base=HERE/"baselines"/f"grpo-{SEED}"
    latest=probes(base,base/"weights.pt",probe)
    last=None
    for budget in BLOCKS:
        level,width=decision(latest,last)
        for variant in NAMES:
            adaptive=variant=="family-frontier"
            cfg=dict(method="grpo",group=4,origin="grpo",seed=SEED,budget=budget,course=variant,
                     family_bank=audit["train"],level=level if adaptive else 0,per_family=width if adaptive else 96)
            summary=run(cfg,bank,rows,FamilySchedule)
            if summary["dev"]>=50:
                verify_candidate(cfg,summary)
                publish()
                return
            folder=HERE/"runs"/key(cfg)/str(budget)
            scores=probes(folder,folder/"weights.pt",probe)
            if adaptive:
                latest=scores
                last=level,width
            publish()
        if last[1]==WIDTHS[-1] and latest[BANDS[last[0]]]["rate"]<.75:
            # Stop only with evidence that the largest rung-specific deck was actually exhausted.
            exhausted=set()
            with (folder.parent/"groups.jsonl").open(encoding="utf-8") as tape:
                import json
                for line in tape:
                    entry=json.loads(line)
                    if entry["kind"]==BANDS[last[0]]:
                        exhausted.add(entry["task"])
            if {r["task_id"] for r in bank[BANDS[last[0]]]}.issubset(exhausted):
                break
    course.register(FOLDER/"complete.json",dict(last_budget=budget,last_level=last,probe=latest))


if __name__=="__main__":
    from frontier import main as run_frontier
    run_frontier()
