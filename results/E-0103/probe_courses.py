"""Жадная проверка лестниц до обучения. Выбирает только из новых учебных задач."""
from collections import defaultdict
from unittest.mock import patch
import random

from protocol import DONORS, HERE, SEED, append, course, digest, read, save
from measure import initialize


def probe():
    net=initialize("grpo",SEED).net
    report={}
    for bank in ("service-bridge","obstacle-bridge"):
        folder=HERE/bank
        pools=read(folder/"train.json")
        summaries={}
        for band,rows in pools.items():
            cells=defaultdict(list)
            for row in rows:
                assert "train" in row["name"]
                cells[row["required"] if bank=="service-bridge" else row["family"]].append(row)
            per=20 if bank=="service-bridge" else 4
            selected=[]
            for tag,data in sorted(cells.items()):
                selected.extend(random.Random(f"E103-probe/{band}/{tag}").sample(data,min(per,len(data))))
            target=folder/"probe"/band
            def record(where,label,info):
                append(folder/"probe-events.jsonl",dict(folder=where.name,event=label,**info))
            with patch.object(course,"note",record):
                course.evaluate(net,selected,target,DONORS["grpo"])
            rides=read(target/"rides.json")
            wanted={r["name"]:r for r in selected}
            summaries[band]=dict(n=len(rides),finish=sum(r["status"]=="SUCCESS" for r in rides),
                                 exact=sum(r["status"]=="SUCCESS" and r["steps"]==r["shortest"] for r in rides),
                                 bumps=sum(r["bumps"] for r in rides),commands=sum(r["steps"] for r in rides))
            if bank=="service-bridge":
                summaries[band]["first_service_visited"]=sum(wanted[r["name"]]["required"][0] in r["services"] for r in rides)
        report[bank]=summaries
    save(HERE/"course-probes.json",dict(origin=digest(DONORS["grpo"]),selection="train only, greedy",results=report))
    print(report,flush=True)


if __name__=="__main__":
    probe()
