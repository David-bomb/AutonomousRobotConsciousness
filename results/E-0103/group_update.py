"""Один шаг Adam по полному GRPO loss группы за эпоху независимо от длины поездки."""
from unittest.mock import patch

from direction_course import train
from frontier_data import FOLDER
from objectives import logps, token_loss, update
from protocol import HERE, SEED, course, digest, read
from retry_candidates import OUT as CALIBRATION
from retry_course import BUDGETS

OUT = HERE/"group-update"
VARIANT = "retry-group-gradient"


def fit_group(learner, paths, advantages, method):
    if method != "grpo" or len(advantages)!=len(paths) or not all(paths):
        raise ValueError("Expected complete GRPO trajectories")
    count = sum(map(len,paths))
    rows = []
    for path, advantage in zip(paths, advantages):
        weight = count/(len(paths)*len(path))
        rows.extend((*record,advantage,weight) for record in path)
    result = []
    for _ in range(2):
        learner.rng.shuffle(rows)
        learner.optim.zero_grad(set_to_none=True)
        loss_sum = clip_sum = 0.
        batch = learner.cfg["batch"]
        for pos in range(0,count,batch):
            part = rows[pos:pos+batch]
            current, old = logps(learner,part)
            adv, weight = current.new_tensor([row[3:] for row in part]).T
            loss, clip = token_loss("grpo",current,old,adv,weight,1.)
            share = len(part)/count
            (loss*share).backward()
            loss_sum += float(loss.detach())*share
            clip_sum += float(clip)*share
        result.append((loss_sum,clip_sum,update(learner)))
    return result


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"direction-course/complete.json").exists()
    assert read(OUT/"check.json")["source"]==digest(HERE/"group_update.py")
    reg = dict(origin="E-0102 GRPO", seed=SEED, cuda=True, group=4, loss="GRPO", lr=.0001, epochs=2,
               change="one exact complete-group gradient/Adam step per epoch; physical minibatch still 48",
               baseline="retry-uniform", train=digest(FOLDER/"train.json"), labels=digest(CALIBRATION/"candidates.json"),
               first=BUDGETS[:3], extra=BUDGETS[-1], extension="if a budget exceeds donor 23 and common uniform control: long and second seed to best budget",
               source={s:digest(HERE/s) for s in ("night.py","objectives.py","group_update.py","direction_course.py","retry_course.py")})
    course.register(OUT/"training-registration.json",reg)
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    tasks={k:rows[k] for k in read(CALIBRATION/"candidates.json")["labels"]}
    assert len(tasks)==720 and all("train" in r["name"] for r in rows.values())
    results=[]
    def pair(seed,budget):
        control=train("retry-uniform",seed,budget,bank,rows,tasks)
        if (HERE/"verified-target.json").exists():
            return
        with patch("night.fit",fit_group):
            score=train(VARIANT,seed,budget,bank,rows,tasks)
        results.append(dict(seed=seed,budget=budget,dev=score,control=control))
    for b in BUDGETS[:3]:
        pair(SEED,b)
        if (HERE/"verified-target.json").exists():
            return
    winners=[r for r in results if r["dev"]>max(23,r["control"])]
    if winners:
        pair(SEED,BUDGETS[-1])
        if (HERE/"verified-target.json").exists():
            return
        best=max((r for r in results if r["dev"]>max(23,r["control"])),key=lambda r:(r["dev"],-r["budget"]))
        for b in BUDGETS:
            pair(SEED+1,b)
            if (HERE/"verified-target.json").exists():
                return
            if b==best["budget"]:
                break
    course.register(OUT/"complete.json",dict(comparisons=results))


if __name__=="__main__":
    main()
