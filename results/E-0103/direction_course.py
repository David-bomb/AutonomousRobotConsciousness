"""Повороты учебных карт и исследование после столкновения при общих весах и группе GRPO."""
import random

from build_rotations import OUT
from retry_course import BUDGETS, FOLDER, RetrySchedule, assess_training
from retry_candidates import OUT as CALIBRATION
from protocol import HERE, SEED, course, digest, read
from family_report import publish
from night import key, run, verify_candidate

VARIANTS=("retry-rotate","retry-bump")
COMBINED="retry-rotate-bump"


class RotationSchedule(RetrySchedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        self.index=read(OUT/"index.json")
        self.orientation_decks={}
        self.rotation_rng=random.Random(f"E103-rotation/{seed}")

    def next(self):
        task,kind=super().next()
        if kind!="background":
            return task,kind
        if not self.orientation_decks.get(task):
            self.orientation_decks[task]=self.rotation_rng.sample(self.index[task],8)
        return self.orientation_decks[task].pop(),"rotated"


def train(variant,seed,budget,bank,rows,tasks):
    descriptor=dict(method="grpo",group=4,origin="grpo",seed=seed,course=variant,budget=budget)
    folder=HERE/"runs"/key(descriptor)/str(budget)
    if (folder/"summary.json").exists():
        summary=read(folder/"summary.json")
    else:
        empty=CALIBRATION/"decisions/uniform-diagnostic.json"
        course.register(empty,dict(eligible=[]))
        cfg=dict(descriptor,family_bank=digest(FOLDER/"train.json"),
                 selection_file=empty.name,selection_sha=digest(empty))
        rotating=variant in ("retry-rotate",COMBINED)
        if rotating:
            cfg["rotation_bank"]=digest(OUT/"train.json")
        if variant in ("retry-bump",COMBINED):
            cfg["temperature_after_bump"]=.5
        summary=run(cfg,bank,rows,RotationSchedule if rotating else RetrySchedule)
    if summary["dev"]>=50 and not (HERE/"verified-target.json").exists():
        verify_candidate(summary["config"],summary)
    if variant!="retry-uniform" and not (HERE/"verified-target.json").exists():
        assess_training(folder,summary["config"],tasks)
    publish()
    return summary["dev"]


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (CALIBRATION/"complete.json").exists()
    assert read(OUT/"check.json")["train"]==digest(OUT/"train.json")
    assert read(OUT/"schedule-check.json")["driver"]==digest(HERE/"direction_course.py")
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    parents={r["task_id"]:r for pool in bank.values() for r in pool}
    labels=read(CALIBRATION/"candidates.json")["labels"]
    tasks={tid:parents[tid] for tid in labels}
    bank.update(read(OUT/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    rows.update(parents)
    assert all("train" in r["name"] for r in rows.values())
    course.register(OUT/"training-registration.json",dict(start="E-0102 GRPO",group=4,seed=SEED,device="cuda",
        budgets=BUDGETS,variants=VARIANTS,rotation="one D4 orientation per independent group, all eight before repetition",
        temperatures=[.25,.5],reference="retry-uniform",first=BUDGETS[:3],second_seed=SEED+1,
        extension="continue a variant beating both 23 and its paired control to 524288; repeat its best budget on new seed",
        combined="try both together if each individually beats its paired control at a common budget",
        source={n:digest(HERE/n) for n in ("direction_course.py","conditional_exploration.py","night.py","objectives.py","family_report.py")}))
    results=[]
    def compare(v,seed,budget):
        base=train("retry-uniform",seed,budget,bank,rows,tasks)
        if (HERE/"verified-target.json").exists():
            return
        score=train(v,seed,budget,bank,rows,tasks)
        item=dict(variant=v,seed=seed,budget=budget,dev=score,control=base)
        results.append(item)
        return item
    for budget in BUDGETS[:3]:
        for v in VARIANTS:
            compare(v,SEED,budget)
            if (HERE/"verified-target.json").exists():
                return
    variants=list(VARIANTS)
    if any(all(any(r["variant"]==v and r["budget"]==b and r["dev"]>r["control"] for r in results)
               for v in VARIANTS) for b in BUDGETS[:3]):
        variants.append(COMBINED)
        for b in BUDGETS[:3]:
            compare(COMBINED,SEED,b)
            if (HERE/"verified-target.json").exists():
                return
    for v in variants:
        candidates=[r for r in results if r["variant"]==v and r["dev"]>max(23,r["control"])]
        if not candidates:
            continue
        long=compare(v,SEED,BUDGETS[-1])
        if (HERE/"verified-target.json").exists():
            return
        if long["dev"]>max(23,long["control"]):
            candidates.append(long)
        best=max(candidates,key=lambda r:(r["dev"],-r["budget"]))
        for b in BUDGETS:
            compare(v,SEED+1,b)
            if (HERE/"verified-target.json").exists():
                return
            if b==best["budget"]:
                break
    course.register(OUT/"complete.json",dict(comparisons=results))


if __name__=="__main__":
    from direction_course import main as run_direction
    run_direction()
