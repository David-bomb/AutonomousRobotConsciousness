"""Проверка расписания на фактических учебных исходах двух первых бюджетов."""
from collections import Counter
import pickle
from pathlib import Path

from protocol import HERE, SEED, course, digest, read
from retention_course import OUT, RetentionSchedule
from retry_course import FOLDER


def main():
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    parent=HERE/"runs"/f"grpo-g4-grpo-s{SEED}-retry-greedy"
    scheduler=RetentionSchedule(bank,SEED)
    captured=[]
    old=set(scheduler.old_wins.values())
    for budget in (65536,131072):
        cfg=read(parent/str(budget)/"summary.json")["config"]
        scheduler.begin_block(cfg)
        failed=set()
        if budget==131072:
            failed={scheduler.old_wins[r["name"]] for r in read(parent/"65536/train-720/rides.json")
                    if r["name"] in scheduler.old_wins and r["status"]!="SUCCESS"}
            assert len(failed)==43
        probe=next(iter(sorted(old)))
        seen=Counter()
        for i in range(1000):
            if i%10==0:
                scheduler.weak.add(probe)
            task,kind=scheduler.next()
            seen[kind]+=1
            if kind=="lost-review":
                assert task in (failed or old)
            if kind=="retained-review":
                assert task in old-failed
            if kind=="targeted":
                assert task in set().union(*scheduler.choices["targeted"].values())
        assert seen["targeted"]==300 and seen["lost-review"]==200 and seen["retained-review"]==100
        assert seen["background"]==200 and seen["retry"]==100 and sum(seen[str(n)] for n in range(1,6))==100
        restored=pickle.loads(pickle.dumps(scheduler))
        assert [scheduler.next() for _ in range(120)]==[restored.next() for _ in range(120)]
        captured.append(dict(budget=budget,gold_old=len(old),lost=len(failed),schedule=seen))
    result=dict(driver=digest(HERE/"retention_course.py"),script=digest(Path(__file__)),
                blocks=captured,restored_equal=True,checked_data="previous physical train-720 rides only")
    course.register(OUT/"schedule-check.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
