"""Сводка попарных исходов и первого расхождения, без вызова симулятора."""
from collections import Counter
import math
from pathlib import Path
from statistics import median

from data53 import ARCHIVE, E47, HERE, lines, read, sha, write


def indexed(rows):
    by_name = {r["name"]: r for r in rows}
    if len(by_name) != len(rows) or len(rows) != 100:
        raise ValueError("Expected 100 distinct dev geometries")
    return by_name


def compare(model, reference):
    if model.keys() != reference.keys():
        raise ValueError("Dev populations differ")
    gains, losses, different, detours = [], [], [], []
    for name in sorted(model):
        a,b = model[name],reference[name]
        if a["success"] > b["success"]:
            gains.append(name)
        if a["success"] < b["success"]:
            losses.append(name)
        if a["moves"] != b["moves"]:
            first = next((i for i,(x,y) in enumerate(zip(a["moves"],b["moves"])) if x!=y),
                         min(len(a["moves"]),len(b["moves"])))
            different.append(dict(name=name,family=a["family"],first_command=first+1,
                 model_status=a["status"],reference_status=b["status"],
                 model_steps=a["steps"],reference_steps=b["steps"]))
        if a["steps"] > b["steps"]:
            detours.append((a["steps"]-b["steps"],name,a["status"],b["status"]))
    m = len(gains)+len(losses)
    p = min(1.,2.*sum(math.comb(m,j) for j in range(min(len(gains),len(losses))+1))/2**m)
    return dict(delta=len(gains)-len(losses),gains=gains,losses=losses,
                exact_mcnemar_two_sided=p,changed_traces=different,
                longest_increases=sorted(detours,reverse=True)[:10])


def main():
    folder = HERE/"runs"
    n = read(HERE/"budget.json")["N"]
    panels = {f"{arm}-{count}":indexed(lines(folder/"P04"/f"{arm}-{count}.jsonl"))
              for arm in "AB" for count in (n//2,n)}
    controls = {"G05":indexed(lines(ARCHIVE)),
                "E47-mix-after-teacher":indexed(lines(E47/"runs/J03/mix.jsonl"))}
    comparisons = {tag:{k:compare(panel,ref) for k,ref in controls.items()}
                   for tag,panel in panels.items()}
    paired = {str(count):compare(panels[f"A-{count}"],panels[f"B-{count}"]) for count in (n//2,n)}
    curves = {}
    for arm in "AB":
        rows = lines(folder/f"P03{arm}"/"episodes.jsonl")
        curves[arm] = dict(episodes=len(rows),unique=len({r["name"] for r in rows}),
             finishes=sum(r["success"] for r in rows),stops=Counter(r["status"] for r in rows),
             commands=sum(r["steps"] for r in rows),mean_gate=sum(r["steps"]*r["mean_gate"] for r in rows)/sum(r["steps"] for r in rows),
             timeouts=[r["name"] for r in rows if r["status"]=="LIMIT"])
    x,y=[read(folder/f"P03{arm}"/"schedule.json") for arm in "AB"]
    assert x==y and len(x)==n
    write(folder/"P04"/"paired.json",dict(final=paired[str(n)],half=paired[str(n//2)],
                controls=comparisons,training=curves,same_schedule=True))


if __name__=="__main__":
    main()
