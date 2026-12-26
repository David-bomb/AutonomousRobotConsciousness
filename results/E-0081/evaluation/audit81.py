"""Audit disjointness and reconstruct signed intervention effects from published raw roots."""
import hashlib,json
from pathlib import Path
import numpy as np
from math_verifier import winner
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/"results/E-0081";RUN=HERE/"runs"
read=lambda p:json.loads(p.read_bytes())
def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines()]


def legacy(split):
    names={k:{r["name"] for r in rr} for k,rr in split["groups"].items()}
    geos={k:{r["geometry"] for r in rr} for k,rr in split["groups"].items()}
    assert len(set.union(*names.values()))==len(set.union(*geos.values()))==sum(map(len,names.values()))==848
    assert not (set(split["old_names"])&set.union(*names.values())) and not ((set(split["old_geometry"])|set(split["dev_geometry"]))&set.union(*geos.values()))
    oldidx=split["old_indices"];oldnames=split["old_names"]
    for arm in "AS":
        allrows=sum((rows(ROOT/f"results/E-0072/runs/A01{t}-{arm}/episodes.jsonl") for t in ("p","t")),[])
        assert [r["i"] for r in allrows]==oldidx and [r["name"] for r in allrows]==oldnames
    y=ROOT/"results/E-0041/runs";h=ROOT/"results/E-0061/runs"
    prior={"Y05_supervised_fit":set(read(y/"Y-SPLIT0/split.json")["fit"]),
           "H05_supervised_fit":set(read(h/"H01/panel.json")["fit"])}
    logs=rows(h/"H04t/episodes.jsonl")
    prior["H05_RL_to_selected_2048"]={r["name"] for r in logs[:2048]}
    return {section:{teacher:len(group&training) for teacher,training in prior.items()} for section,group in names.items()}


def main():
    out=HERE/"evaluation/V81-S";out.mkdir(exist_ok=False)
    split=read(RUN/"M00/split.json");lineage=legacy(split);scales=read(RUN/"M01/scales.json")
    cs={k:v["c"] for k,v in scales.items()};cs.update(C0=0.,C1=1.)
    cal=rows(RUN/"M01/maps.jsonl");test=rows(RUN/"M02/maps.jsonl");author=read(RUN/"M02/result.json")
    for section,rr in (("C",cal),("H",test)):
        assert [r["name"] for r in rr]==[v["name"] for v in split["groups"][section]]
    def pick(r,c):
        if not r["root"]:return None
        u=r["root"];return winner(np.asarray(u["delta"],np.float32),int(u["g"]),np.asarray(u["ids"]),c)
    calib=[r for r in cal if r["root"]]
    for k,data in scales.items():assert sum(pick(r,data["c"])!=r["root"]["g"] for r in calib)==data["count"]
    base=[r["base"] for r in test];selected={};sets={}
    for tag,c in cs.items():
        results=[];changed=set()
        for i,r in enumerate(test):
            if r["root"]:
                a=pick(r,c);actual=r["root"]["branches"][str(a)]
                if a!=r["root"]["g"]:changed.add(i)
            else:actual=r["base"]
            results.append(actual)
        selected[tag]=results;sets[tag]=changed
        assert sum(r["success"] for r in results)==author["variants"][tag]["success"] and len(changed)==author["variants"][tag]["changed"]
    units=lambda r:2000*r["success"]-min(200,r["steps"])
    report={}
    for target in ("05","15","30"):
        p,n="P"+target,"N"+target;m=min(len(sets[p]),len(sets[n]))
        balanced={}
        for tag in (p,n):
            indices=sorted(sets[tag],key=lambda i:hashlib.sha256(("8103/"+test[i]["name"]).encode()).digest())[:m]
            balanced[tag]=[selected[tag][i] if i in indices else base[i] for i in range(len(base))]
            assert [test[i]["name"] for i in indices]==author["paired"][target]["keep"][tag]
        diff=[x["success"]-y["success"] for x,y in zip(balanced[p],balanced[n])]
        net=sum(diff);du=sum(units(x)-units(y) for x,y in zip(balanced[p],balanced[n]))
        ref=author["paired"][target]
        assert (net,du,m,len(sets[p]&sets[n]))==(ref["balanced"]["net"],ref["balanced"]["return_units"],ref["count"],ref["overlap"])
        report[target]=dict(positive=len(sets[p]),negative=len(sets[n]),matched=m,overlap=ref["overlap"],net=net,return_units=du)
    q=report["15"];assert author["primary"]==((q["net"]>=2 and q["return_units"]>0) if q["matched"]>=8 else None)
    best=max(("P05","P15","P30"),key=lambda k:(sum(r["success"] for r in selected[k]),sum(units(r) for r in selected[k]),-abs(cs[k]),-int(k[1:])))
    assert best==author["winner"]
    result=dict(n=len(test),eligible=sum(r["root"] is not None for r in test),matched=report,primary=author["primary"],
                positive=best,lineage=lineage,split_sha=hashlib.sha256((RUN/"M00/split.json").read_bytes()).hexdigest())
    (out/"result.json").write_text(json.dumps(result,indent=2),encoding="utf-8");print(result)


if __name__=="__main__":main()
