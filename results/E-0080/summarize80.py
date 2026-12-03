"""Парные исходы, первые расхождения и сводка физического R01 без новых поездок."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from store80 import HERE,BASELINE,DEV,rows,sha,write

def main():
    variants=("initial","teacher","force","unary","hidden","u08","u16","u24")
    summary={tag:json.loads((HERE/f"D01-{tag}-end.json").read_bytes()) for tag in variants}
    table={tag:{r["name"]:r for r in rows(HERE/f"D01-{tag}.jsonl")} for tag in variants}
    table["G05"]={r["name"]:r for r in rows(BASELINE)}
    names={r["name"] for r in rows(DEV)}
    assert len(names)==100 and all(set(t)==names for t in table.values())
    for t in table.values():
        assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in t.values())
    chief=max(("u08","u16","u24"),key=lambda k:summary[k]["score"])
    comparisons={}
    for a,b in ([("G05",tag) for tag in variants]+[("initial","teacher"),("teacher","unary"),
                ("teacher","hidden"),("teacher","force"),("teacher",chief),("initial",chief)]):
        old,new=table[a],table[b]
        changed={k:sum(old[n][k]!=new[n][k] for n in names)
                 for k in ("moves","steps","status","refuels","repairs")}
        comparisons[f"{a} -> {b}"]=dict(changed=changed,
            gained=sorted(n for n in names if old[n]["success"]<new[n]["success"]),
            lost=sorted(n for n in names if old[n]["success"]>new[n]["success"]))
    casebook=[]
    for name in sorted(names):
        r=table["force"][name];base=table["G05"][name]
        if r["moves"]==base["moves"]:
            continue
        t=next(i+1 for i,(a,b) in enumerate(zip(r["moves"],base["moves"])) if a!=b)
        step,k,target,d,actual,a,b,c,reduced=next(e for e in r["conflict_trace"] if e[0]==t)
        assert base["moves"][t-1]==str(a) and c==b==int(r["moves"][t-1])
        casebook.append(dict(name=name,step=t,kind="FR"[k],target_index=target,
                        nearest_distance=d,target_distance=actual,reduced=bool(reduced),
                        base_move=a,advice=b,g05=base["status"],force=r["status"]))
    episodes=rows(HERE/"R01-episodes.jsonl");updates=rows(HERE/"R01-updates.jsonl")
    fit=json.loads((HERE/"L01-split.json").read_bytes())
    assert len(episodes)==384 and len(updates)==24 and all(e["name"] in fit["rl"] for e in episodes)
    assert not(set(fit["rl"]) & (set(fit["fit"])|set(fit["held"])))
    rl=dict(maps=len({r["name"] for r in episodes}),episodes=len(episodes),
       steps=sum(r["steps"] for r in episodes),conflicts=sum(len(r["accept"]) for r in episodes),
       successes=sum(r["success"] for r in episodes),nonzero=sum(r["gradient"]>0 for r in updates),
       final_l2=updates[-1]["l2"],groups_with_different_returns=sum(max(q)>min(q) for u in updates for q in u["returns"]))
    result=dict(selected=chief,dev=summary,paired=comparisons,force_first_divergence=casebook,
                force_lost_first_target_farther_and_reduced=sum(c["g05"]=="SUCCESS" and c["force"]!="SUCCESS"
                    and c["target_distance"] is not None and c["target_distance"]>c["nearest_distance"]
                    and c["reduced"] for c in casebook),rl=rl,
                sha256={p.name:sha(p) for p in sorted(HERE.glob("*.jsonl"))})
    write(HERE/"analysis.json",result)
    print(chief,summary[chief]["score"],rl,result["force_lost_first_target_farther_and_reduced"])
if __name__=="__main__":
    main()

