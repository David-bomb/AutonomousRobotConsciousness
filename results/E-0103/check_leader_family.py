"""Проверка фронтира, семплера, повторов и возобновления перед новой матрицей методов."""
from collections import Counter
from pathlib import Path
import pickle

from leader_family import FRONT, UNIFORM, MAPS, FOLDER, HERE, OUT, SEED, NativeFamilySchedule, register
from protocol import course, digest, read


def main():
    spec=register()
    result=read(OUT/"calibration-result.json")
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    bank.update({"goal-"+k:v for k,v in read(MAPS/"train.json").items()})
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    labels=result["labels"]
    assert set(labels)=={r["task_id"] for r in bank["native"]}
    counts=Counter()
    for tid,tag in labels.items():
        file=OUT/"calibration"/(tid+".json")
        d=read(file)
        assert digest(file)==tag["tape"] and d["task"]==tid and "train" in rows[tid]["name"]
        win=bool(d["greedy"]["success"])
        n=sum(r["success"] for r in d["sampled"])
        assert len(d["sampled"])==8 and n==tag["sampled_wins"] and tag["kind"]==("greedy-finish" if win else "recoverable" if n else "no-finish")
        counts[tag["kind"]]+=1
    schedules={}
    if result["eligible"]:
        for variant in (FRONT,UNIFORM):
            scheduler=NativeFamilySchedule(bank,SEED)
            scheduler.begin_block(dict(course=variant))
            seen=Counter()
            for i in range(4000):
                if i==2000:
                    restored=pickle.loads(pickle.dumps(scheduler))
                tid,kind=scheduler.next()
                if i>=2000:
                    assert restored.next()==(tid,kind)
                assert "train" in rows[tid]["name"]
                if kind=="recoverable":
                    assert labels[tid]["kind"]=="recoverable" and i%10<4
                if kind=="all-native":
                    assert tid in labels
                if kind.startswith("goal-"):
                    assert i%10 in (6,7)
                if i%10==8:
                    assert kind==str(1+(i//10)%5)
                if i%3==0:
                    scheduler.weak.add(tid)
                    if i>=2000:
                        restored.weak.add(tid)
                seen[kind]+=1
            assert seen["recoverable"]==(1600 if variant==FRONT else 0)
            assert sum(v for k,v in seen.items() if k.startswith("goal-"))==800 and seen["retry"]>390
            schedules[variant]=seen
    receipt=dict(driver=spec["driver"],script=digest(Path(__file__)),calibration=digest(OUT/"calibration-result.json"),
                 counts=counts,schedules=schedules,restored_per_variant=2000 if result["eligible"] else 0,
                 original_losses=digest(HERE/"objective-check.json"))
    course.register(OUT/"schedule-check.json",receipt)
    print("Native family check",dict(counts),result["eligible"],flush=True)


if __name__=="__main__":
    main()
