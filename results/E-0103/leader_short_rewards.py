"""Сверить награду, число стартов и масштаб обновления для двух размеров одной матрицы."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from leader_frontier import OUT
from protocol import HERE, METHODS, SEED, course, digest, read


def main():
    rows=[]
    for group in (16,32):
        for method in METHODS:
            root=HERE/"runs"/f"{method}-g{group}-family28-s{SEED}-leader-native-frontier"
            folder=root/"65536"
            point=read(folder/"summary.json")
            audit=read(folder/"tape-audit.json")
            profile=read(folder/"reward-profile.json")
            c=Counter()
            grads=[]
            clip=[]
            seen=set()
            samples=[]
            with (root/"groups.jsonl").open(encoding="utf-8") as file:
                for index,line in enumerate(file,1):
                    r=json.loads(line)
                    assert r["group"]==index and len(r["rides"])==group
                    n=r["wins"]
                    gains=[item["actual_return"] for item in r["rides"]]
                    seen.add(r["task"])
                    assert sum(x>0 for x in gains)==n
                    kind="no_finish" if n==0 else "mixed" if n<group else "wins_length_signal" if min(gains)!=max(gains) else "identical_wins"
                    c[kind]+=1
                    c.update(groups=1,rides=group,accepted=r["accepted"],finishes=n,commands=sum(item["steps"] for item in r["rides"]),
                             discarded_commands=0 if r["accepted"] else sum(item["steps"] for item in r["rides"]))
                    samples.extend(x for x in gains if x)
                    if r["mean_loss"] is not None:
                        grads.append(r["max_grad"])
                        clip.append(r["clip_fraction"])
                    if index==point["groups"]: break
            assert c["commands"]==point["commands"] and c["finishes"]==audit["train"]["wins"]
            assert c["mixed"]+c["wins_length_signal"]==audit["train"]["varied"] and len(seen)==audit["distinct_tasks"]
            assert median(samples)==profile["successful_return"]["median"] if samples else profile["successful_return"] is None
            rows.append(dict(method=method,G=group,dev=point["dev"],stage=point["stage"],unique_tasks=len(seen),adam=point["updates"],
                             max_preclip_norm=max(grads,default=0),median_group_clip=median(clip) if clip else None,
                             positive_reward_median=median(samples) if samples else None,**c,summary=digest(folder/"summary.json"),
                             tape_audit=digest(folder/"tape-audit.json")))
    course.register(OUT/"short-reward-check.json",dict(code=digest(Path(__file__)),registration=digest(OUT/"training-registration.json"),rows=rows))
    print([(r["method"],r["G"],r["groups"],r["unique_tasks"],r["no_finish"],r["mixed"],r["wins_length_signal"],r["positive_reward_median"]) for r in rows],flush=True)


if __name__=="__main__":
    main()
