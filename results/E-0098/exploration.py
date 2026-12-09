"""Проверка роли исследовательских действий на одной фиксированной карте."""
import random
from pathlib import Path

from probe import best, network, raw_scores
from study import E96, E97, HERE, StudyRide, digest, lines, save, torch


@torch.no_grad()
def main():
    row=next(row for row in lines(E96/"stage.jsonl") if row["name"]=="c96-stage-p2-004")
    weights=E97/"log-v1/p2-n80/weights.pt"
    seed=98100
    count=128
    epsilon=.1
    save(HERE/"exploration-plan.json",dict(map=row["name"],weights=digest(weights),
         source=digest(Path(__file__)),episodes=count,first_seed=seed,epsilon=epsilon,
         metrics=["finishes","ever_left_start","steps_on_success"],frozen=True))
    model=network(weights)
    cache={}
    records=[]
    for i in range(count):
        rng=random.Random(seed+i)
        ride=StudyRide(row,"log-v1")
        start=ride.view().position
        left=False
        random_steps=[]
        while True:
            view=ride.view()
            if view not in cache:
                cache[view]=best(raw_scores(model,[view])[0],range(8))
            action=cache[view]
            if rng.random()<epsilon:
                action=rng.randrange(8)
                random_steps.append(ride.env.steps+1)
            _,done=ride.step(action)
            left |= ride.view().position!=start
            if done:
                break
        records.append(dict(ride.record(),seed=seed+i,ever_left_start=left,random_steps=random_steps))
    save(HERE/"exploration-rides.json",records)
    from statistics import median
    summary=dict(episodes=count,finishes=sum(r["success"] for r in records),
                 ever_left_start=sum(r["ever_left_start"] for r in records),
                 median_winning_steps=median(r["steps"] for r in records if r["success"]))
    save(HERE/"exploration-result.json",summary)
    print(summary)


if __name__=="__main__":
    main()
