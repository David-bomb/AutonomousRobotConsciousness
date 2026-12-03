"""Run one E68 phase, preserving complete output and failures under a new ID."""
import argparse,time,traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from common68 import G,HERE,PIN,ROOT,RUN,dev,episode,fit,panel,read,rows,save,sha,stream


def dataset():
    return [(folder,r) for folder in (RUN/"H-P1",RUN/"H-A") if (folder/"result.json").exists()
            for r in rows(folder/"maps.jsonl")]


def pair(source,target):
    left={r["name"]:r for r in source};right={r["name"]:r for r in target}
    assert len(source)==len(target)==len(left)==len(right)==100 and set(left)==set(right)
    both=[(left[k],r) for k,r in right.items()]
    return dict(n=len(both),base=sum(a["success"] for a,b in both),score=sum(b["success"] for a,b in both),
        gains=[b["name"] for a,b in both if b["success"]>a["success"]],
        losses=[b["name"] for a,b in both if b["success"]<a["success"]],
        changed=sum(a["moves"]!=b["moves"] for a,b in both),
        changed_original_success=sum(a["success"] and a["moves"]!=b["moves"] for a,b in both),
        by_family=dict(sorted(Counter(b["family"] for a,b in both if b["success"]).items())))


def run(tag,out,pool):
    if tag=="H00":
        archive=G/"runs/G05-u12-dev.jsonl"
        assert sha(archive)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
        arch=rows(archive);lookup={r["name"]:r for r in arch}
        rr=stream(pool,episode,[(c,None,None) for c in dev()],out/"episodes.jsonl")
        fields=("name","family","steps","status","success","moves","refuels","repairs")
        for r in rr:assert all(r[k]==lookup[r["name"]][k] for k in fields) and r["changes"]==0
        return dict(pair=pair(arch,rr),exact=len(rr),steps=sum(r["steps"] for r in rr),archive_sha=sha(archive))
    if tag in ("H-P1","H-A","H-X"):
        from labels68 import collect
        names=panel()["diag"] if tag=="H-X" else panel()["train"]
        if tag=="H-P1":names=names[:100]
        if tag=="H-A":
            pilot=read(RUN/"H-P1/result.json")
            names=names[100:] if pilot["accepted"] and 1.5*9*pilot["seconds"]<=2700 else []
        save(out/"panel.json",names)
        rr=stream(pool,collect,[(c,str(out)) for c in fit(names)],out/"maps.jsonl")
        return dict(maps=len(rr),states=sum(len(r["ticks"]) for r in rr),accepted=sum(r["accepted"] for r in rr),
                    reasons=Counter(e["reason"] for r in rr for e in r["labels"]),base=sum(r["success"] for r in rr))
    if tag in ("H-IP","H-IT"):
        from train68 import imitate
        return imitate(tag,out,dataset())
    if tag in ("H-D","H-F"):
        base=rows(RUN/"H00/episodes.jsonl");result={};arms=("order","unordered") if tag=="H-D" else ("ppo",)
        for arm in arms:
            cp=RUN/"H-IT"/(arm+".pt") if tag=="H-D" else RUN/"H-RT/frozen.pt"
            rr=stream(pool,episode,[(c,str(cp),None) for c in dev()],out/(arm+".jsonl"))
            result[arm]=dict(weights_sha=sha(cp),episodes_sha=sha(out/(arm+".jsonl")),**pair(base,rr))
        if tag=="H-D":result["order_vs_unordered"]=pair(rows(out/"unordered.jsonl"),rows(out/"order.jsonl"))
        else:result["ppo_vs_order"]=pair(rows(RUN/"H-D/order.jsonl"),rr)
        return result
    if tag in ("H-RP","H-RT"):
        from train68 import rl
        return rl(tag,out,pool)
    raise ValueError(tag)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices="H00 H-P1 H-A H-X H-IP H-IT H-D H-RP H-RT H-F".split())
    args=parser.parse_args();tag=args.phase;out=RUN/tag;out.mkdir(parents=True,exist_ok=False);start=time.time()
    try:
        extra={ROOT/"results/E-0052/oracle52.py":"140cbcd74aa8c3cc92b107b59d1b4de739c2b9d16f1f07ce2ab6072799d1dc0a",
               ROOT/"results/E-0052/teacher52.dll":"d340b5a82bd8435c7eed6e53c68ef473008b63dc6475d5bac609b7ae1c8edb9c"}
        for p,want in extra.items():assert sha(p)==want
        save(out/"inputs.json",dict(start=start,tag=tag,workers=3,sources={p.name:sha(p) for p in HERE.glob("*.py")},
             pinned={str(p):h for p,h in (PIN|extra).items()}))
        with ProcessPoolExecutor(max_workers=3) as pool:r=run(tag,out,pool)
        r["seconds"]=time.time()-start;save(out/"result.json",r);print(r,flush=True)
    except BaseException:
        (out/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8");raise


if __name__=="__main__":main()
