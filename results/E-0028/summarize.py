"""Pair registered dev outcomes and summarize interventions on identical snapshots."""
from collections import Counter
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def read(stage):
    rows=[json.loads(line) for line in (HERE/"runs"/stage/"dev.jsonl").read_text(encoding="utf-8").splitlines()]
    names={r["name"] for r in rows}
    if len(names)!=100 or len(rows)!=100:
        raise ValueError(f"{stage} has {len(names)} distinct maps and {len(rows)} rows")
    return {r["name"]:r for r in rows}


def stats(rows,reference):
    gain=loss=on=on_steps=changed=changed_steps=0
    for r in rows:
        other=reference[r["name"]]
        gain+=int(r["success"]>other["success"])
        loss+=int(r["success"]<other["success"])
        on+=int("1" in r["admit"])
        on_steps+=r["admit"].count("1")
        n=sum(a!=b for a,b in zip(r["base"],r["moves"],strict=True))
        changed+=int(n>0)
        changed_steps+=n
    return dict(maps=len(rows),finishes=sum(r["success"] for r in rows),gains=gain,losses=loss,
        admitted_maps=on,admitted_steps=on_steps,changed_maps=changed,changed_steps=changed_steps)


def main():
    stages={stage:read(stage) for stage in ("RG00","RG01","RG03","RG04")}
    comparisons={}
    effects={}
    for stage,records in stages.items():
        if records.keys()!=stages["RG00"].keys():
            raise ValueError("dev records differ")
        families=sorted({r["family"] for r in records.values()})
        groups={f:[r for r in records.values() if r["family"]==f] for f in families}
        groups["other90"]=[r for r in records.values() if r["family"]!="rings"]
        groups["all"]=list(records.values())
        refs=("RG00","RG01","RG03") if stage=="RG04" else ("RG00","RG01")
        comparisons[stage]={ref:{k:stats(rs,stages[ref]) for k,rs in groups.items()} for ref in refs}
        cases=[]
        for r in records.values():
            for ref in refs:
                old=stages[ref][r["name"]]
                if r["success"]==old["success"]:
                    continue
                first=next((i for i,(a,b) in enumerate(zip(r["moves"],old["moves"])) if a!=b),None)
                cases.append(dict(name=r["name"],family=r["family"],ref=ref,gain=r["success"]-old["success"],
                    first_trace_difference=first,first_base_intervention=r["first_difference"],steps=r["steps"],
                    status=r["status"],old_status=old["status"]))
        effects[stage]=cases
    diag=Counter()
    for r in stages["RG03"].values():
        diag.update(r["same_view"])
    result=dict(comparisons=comparisons,effects=effects,rg03_same_view=diag)
    (HERE/"analysis.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    for stage in stages:
        print(stage,{g:comparisons[stage]["RG00"][g] for g in ("all","rings","other90")})
    print("RG03 same view",dict(diag))
    for stage,cases in effects.items():
        if stage in ("RG03","RG04"):
            print(stage,[(c["ref"],c["name"],c["gain"],c["first_trace_difference"]) for c in cases])


if __name__=="__main__":
    main()
