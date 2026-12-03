"""Aggregate immutable author trajectories and bind the selected development policy to files."""
from collections import Counter
import json
from pathlib import Path
import platform
import sys
import scipy
from actor88 import HERE,ROOT,np,sha,torch
from data88 import PINS,RUNS,read,write
from actor73 import G_PATH,GH
def lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines() if s]
def reduce_rows(rows):
    c=Counter();reasons=Counter()
    for r in rows:
        c.update(r["counts"]);reasons.update(r["reasons"])
    return dict(maps=len(rows),wins=sum(r["success"] for r in rows),steps=sum(r["steps"] for r in rows),
         statuses=dict(Counter(r["status"] for r in rows)),successful_length=sum(r["steps"] for r in rows if r["success"]),
         seconds=sum(r["seconds"] for r in rows),refuels=sum(r["refuels"] for r in rows),repairs=sum(r["repairs"] for r in rows),
         reasons=dict(reasons),counts=dict(c))
def compare_keys(aa,bb):
    result=[];gains=[];losses=[];commands=0
    for a,b in zip(aa,bb,strict=True):
        assert a["name"]==b["name"] and a["family"]==b["family"]
        if a["moves"]!=b["moves"]:commands+=1
        if a["success"]!=b["success"]:
            (gains if a["success"] else losses).append(a["name"])
            div=next((i for i,(x,y) in enumerate(zip(a["moves"],b["moves"])) if x!=y),min(a["steps"],b["steps"]))
            result.append(dict(name=a["name"],family=a["family"],first_divergence=div,status=[a["status"],b["status"]],steps=[a["steps"],b["steps"]]))
    return dict(n=len(aa),plus=len(gains),minus=len(losses),net=len(gains)-len(losses),changed_tapes=commands,swings=result)
def panel(tag):
    out=RUNS/tag;keys=["G05","I-initial","I-final","J-initial","J-final"]
    data={k:lines(out/(k+".jsonl")) for k in keys};groups=sorted({r["family"] for r in data["G05"]})+["all","others"]
    result={}
    for g in groups:
        rows={k:[r for r in v if g=="all" or g==r["family"] or (g=="others" and r["family"]!="rings")] for k,v in data.items()}
        result[g]=dict(arms={k:reduce_rows(rr) for k,rr in rows.items()},
             pairs={a+"/"+b:compare_keys(rows[a],rows[b]) for a,b in [("J-final","I-final"),("J-final","J-initial"),("I-final","I-initial"),("J-initial","I-initial"),("J-final","G05"),("J-initial","G05")]})
    return result
def main():
    geom=read(RUNS/"RG00/result.json");witness=read(RUNS/"RG01b/result.json")
    native={tag:dict(**read(RUNS/tag/"result.json"),rollouts=reduce_rows(lines(RUNS/tag/"episodes.jsonl")))
             for tag in ("RG02p-I","RG02p-J","RG02t-I","RG02t-J")}
    examples=[]
    for row in lines(RUNS/"RG01b/maps.jsonl"):
        for v in row["views"]:
            if v["I"]["accuracy"]!=v["J"]["accuracy"] or (v["J"]["n"] and row["family"]!="rings"):
                examples.append(dict(name=row["name"],family=row["family"],step=v["step"],target=v["target"],
                     correct=v["correct"],J=[v["J"]["top"],v["J"]["mass"],v["J"]["n"]],I=[v["I"]["top"],v["I"]["mass"],v["I"]["n"]]))
    hd,dev=panel("RG03H"),panel("RG03D");selector=read(RUNS/"RG03D/result.json")
    met=dict(exact=dict(error=geom["max_error"],laws={k:{m:p[m] for m in ("histories","fourth_count","K","top_right","three_right")} for k,p in geom["laws"].items()}),
             witness=witness,witness_examples=examples,budget=read(RUNS/"budget.json"),native=native,H=hd,D=dev,selector=selector)
    write(HERE/"metrics.json",met)
    files=set(p for p in RUNS.rglob("*") if p.is_file())|set(HERE.glob("*.py"))
    files|={HERE/s for s in ("protocol.md","hypothesis.md","rings.cpp","build.cmd","rings88.dll","metrics.json")}
    files|=set(PINS)|{G_PATH}
    for path in ["results/E-0073/actor73.py","results/E-0073/native73.py","results/E-0073/data73.py","results/E-0073/sampler.py",
                 "results/E-0073/growth73.dll","results/E-0065/policy_impl.py","results/E-0065/tree.py","results/E-0038/exits.py",
                 "results/E-0021/conditional/guarded/policy_impl.py","results/E-0021/conditional/guarded/route_base.py",
                 "results/E-0021/conditional/guarded/direction_base.py","results/E-0018/policy.py",
                 "maze/interface.py","maze/grid.py","maze/environment.py","maze/levels.py"]:
        files.add(ROOT/path)
    for mod in tuple(sys.modules.values()):
        fn=getattr(mod,"__file__",None)
        if fn and Path(fn).is_file() and Path(fn).resolve().is_relative_to(ROOT) and not Path(fn).resolve().is_relative_to(ROOT/"venv"):
            files.add(Path(fn).resolve())
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
    assert all(sha(p)==s for p,s in PINS.items()) and sha(G_PATH)==GH
    sel=selector["selected"];selected=RUNS/"RG03D/selected.pt";trace=RUNS/"RG03D"/("J-"+sel+".jsonl")
    assert selector["sha"]==sha(selected)==sha(RUNS/"RG02t-J"/(sel+".pt"))
    write(HERE/"handoff.json",dict(root=str(ROOT),actor="actor88.load_policy",arm="J",selected=sel,
          weights=str(selected),weights_sha=sha(selected),trace=str(trace),trace_sha=sha(trace),
          baseline_sha=GH,torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,
          python=platform.python_version(),sha256=hashes))
    dest=HERE/"replay-request.md"
    dest.write_text(f"# RG04 · передача B\n\nВыбран J-{sel}. Штатный вход actor88.load_policy(Path(weights)). По одному новому актору и среде на каждую из 100 карт E18-dev. Все поля эталона — name, family, moves (строка индексов Move 0…7), status (имя), success, steps, refuels, repairs.\n\nВеса: {selected}; SHA-256 {sha(selected)}.\n\nЭталон: {trace}; SHA-256 {sha(trace)}.\n\nМанифест авторских материалов handoff.json, первичные сводки metrics.json. В V88-FIT-1 панель хранится в RG01b; RG01 — сохранённая аварийная запись. Просьба сохранить независимый полный повтор, сверку данных и письменный вердикт в evaluation/ и review.md. Лабораторная цель проверки geometry-e88-hypothesis-v1.\n",encoding="utf-8")
    print("Selected",sel,sha(selected),"files",len(hashes))
if __name__=="__main__":main()

