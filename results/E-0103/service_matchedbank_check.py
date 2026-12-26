"""Воспроизвести учебные поездки из 18 ветвей фазы 175 и сверить их с фазой 165."""
from pathlib import Path
from collections import Counter
import json
import sys
import torch

from protocol import HERE,course,digest,read,SEED
from service_closefamily_check import inspect
from service_matchedbank48 import OUT,BASE,LESSON,METHODS,G,T,COLS,COUNTS,SOURCE,reference
from frontier_data import FOLDER

def main(cap):
    torch.set_num_threads(1)
    assert cap in COUNTS and LESSON=="all"
    cfg=read(OUT/"registration.json")
    assert cfg["driver"]==digest(HERE/"service_matchedbank48.py")
    assert cfg["group_budget"]==list(COUNTS) and cfg["methods"]==list(METHODS)
    assert cfg["selection"]==digest(BASE/"selection.json")and cfg["orders"]==digest(OUT/"orders.json")
    assert cfg["train"]==digest(FOLDER/"train.json")and cfg["weights"]==digest(SOURCE/"weights.pt")
    baseline=torch.load(SOURCE/"weights.pt",map_location="cpu",weights_only=True)["state"]
    selection=read(BASE/"selection.json")
    bank={p["task_id"]:p for p in read(FOLDER/"train.json")["native"]}
    orders=read(OUT/"orders.json")[str(SEED)][:cap]
    assert len(orders)==len(set(t for t,k in orders))==cap
    assert len(bank)==960 and all("train"in x["name"]for x in bank.values())
    stats={}
    matrix={}
    for g in G:
        counts=Counter()
        matched=[]
        for m in METHODS:
            tag=f"{m}-g{g}-matchedbank48-{LESSON}-s{SEED}-matchedbank48"
            folder=HERE/"runs"/tag
            paths=[q.parent for q in folder.glob("*/summary.json")if q.parent.name.isdigit()and read(q)["config"].get("planned_groups")==cap]
            assert len(paths)==1,(tag,cap,paths)
            path=paths[0]
            s=read(path/"summary.json")
            assert s["groups"]==cap and int(path.name)==s["config"]["budget"]==s["commands"]
            assert s["config"]["group_plan"]==digest(OUT/"registration.json")
            v=inspect(path,bank,selection,baseline)
            assert v["order"]==[task for task,k in orders]
            assert v["g"]==g and v["method"]==m and v["counts"]["rides"]==g*cap
            old=reference(m,g)
            n=read(old/"2048/summary.json")["groups"]
            a=[json.loads(l)for l in (old/"groups.jsonl").read_bytes().splitlines()[:n]]
            b=[json.loads(l)for l in (folder/"groups.jsonl").read_bytes().splitlines()[:cap]]
            assert [[p["task"],p["kind"]]for p in b]==orders
            assert 0<n<=cap and a[0]["rides"]==b[0]["rides"]
            v["reference_groups"]=n
            v["identical_prefix_groups"]=sum(i["rides"]==j["rides"]for i,j in zip(a,b[:n],strict=True))
            stats[tag]=v
            counts.update(v["counts"])
            matched.append(v)
        assert len(set(m["first"][0]for m in matched))==1
        matrix[str(g)]=dict(dev=[m["dev"]for m in matched],updates=[m["counts"]["updates"]for m in matched],
                            costs=[m["counts"]["commands"]for m in matched],counts=counts)
        print(cap,g,matrix[str(g)]["dev"],matrix[str(g)]["updates"],counts["commands"],flush=True)
    total=Counter()
    for rec in stats.values():total.update(rec["counts"])
    assert total["rides"]==cap*len(METHODS)*sum(G)
    course.register(OUT/f"matched-{cap}.json",dict(code=digest(Path(__file__)),verifier=digest(HERE/"service_closefamily_check.py"),
        registration=digest(OUT/"registration.json"),cap=cap,seed=SEED,by_group=matrix,methods=METHODS,totals=total,details=stats,
        scope="First seed only. Includes rejected groups. Exact replay of recorded physical training commands and independent recounts of stage and dev records. No new evaluation rides. Budgets denote 8 or 16 cumulative training groups, never add their command totals."))
    print(dict(total))

if __name__=="__main__":main(int(sys.argv[1]))
