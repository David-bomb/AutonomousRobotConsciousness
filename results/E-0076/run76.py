"""Run one E76 phase, preserving complete output and failures under a new ID."""
import argparse,time,traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from common76 import pure,G,HERE,PIN,ROOT,RUN,dev,episode,fit,panel,read,rows,save,sha,stream


def dataset():
    return [(folder,r) for folder in (RUN/"P-P",RUN/"P-A") if (folder/"result.json").exists()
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
    if tag=="P00":
        archive=G/"runs/G05-u12-dev.jsonl"
        assert sha(archive)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
        arch=rows(archive);lookup={r["name"]:r for r in arch}
        rr=stream(pool,pure,dev(),out/"g05.jsonl")
        fields=("name","family","steps","status","success","moves","refuels","repairs")
        for r in rr:assert all(r[k]==lookup[r["name"]][k] for k in fields)
        common=stream(pool,episode,[(c,None,None) for c in dev()],out/"episodes.jsonl")
        return dict(pair=pair(arch,common),exact_g05=len(rr),steps_g05=sum(r["steps"] for r in rr),archive_sha=sha(archive))
    if tag in ("P-P","P-A","P-X"):
        from data76 import collect
        names=panel()["diag"] if tag=="P-X" else panel()["train"]
        if tag=="P-P":names=names[:100]
        if tag=="P-A":
            pilot=read(RUN/"P-P/result.json")
            estimate=1.5*7*pilot["seconds"]
            deadline=Path("projects/blind-navigation-inference/work/prefix/attempt-1/attempt.key").stat().st_mtime+150*60
            names=names[100:] if pilot["after"] and estimate<=2700 and deadline-time.time()>=estimate+2100 else []
        save(out/"panel.json",names)
        rr=stream(pool,collect,[(c,str(out)) for c in fit(names)],out/"maps.jsonl")
        return dict(maps=len(rr),states=sum(len(r["ticks"]) for r in rr),after=sum(r["after"] for r in rr),
                    incomplete=sum(e["replay"]["unresolved"]>0 for r in rr for e in r["labels"]),base=sum(r["success"] for r in rr))
    if tag in ("P-IP","P-IT"):
        from train76 import imitate
        return imitate(tag,out,dataset())
    if tag in ("P-D","P-F"):
        base=rows(RUN/"P00/episodes.jsonl");result={};arms=("replay","graph") if tag=="P-D" else ("ppo",)
        for arm in arms:
            cp=RUN/"P-IT"/(arm+".pt") if tag=="P-D" else RUN/"P-RT/frozen.pt"
            rr=stream(pool,episode,[(c,str(cp),None) for c in dev()],out/(arm+".jsonl"))
            result[arm]=dict(weights_sha=sha(cp),episodes_sha=sha(out/(arm+".jsonl")),**pair(base,rr))
        if tag=="P-D":result["replay_vs_graph"]=pair(rows(out/"graph.jsonl"),rows(out/"replay.jsonl"))
        else:result["ppo_vs_replay"]=pair(rows(RUN/"P-D/replay.jsonl"),rr)
        return result
    if tag in ("P-RP","P-RT"):
        from train76 import rl
        return rl(tag,out,pool)
    raise ValueError(tag)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices="P00 P-P P-A P-X P-IP P-IT P-D P-RP P-RT P-F".split())
    args=parser.parse_args();tag=args.phase;out=RUN/tag;out.mkdir(parents=True,exist_ok=False);start=time.time()
    try:
        extra={HERE/"prefix76.dll":"90da62f22d60cfec6d22ad5d68a564aba041c79144fcb9d6a63f2ecedf8d7a0b",
               HERE/"prefix76.cpp":"aab116d1d13b7f40ae9ccb5c781fd9da5984a0cf70eeeb99d96b71c34c1248e0",
               ROOT/"results/E-0052/oracle52.py":"140cbcd74aa8c3cc92b107b59d1b4de739c2b9d16f1f07ce2ab6072799d1dc0a",
               ROOT/"results/E-0052/teacher52.dll":"d340b5a82bd8435c7eed6e53c68ef473008b63dc6475d5bac609b7ae1c8edb9c"}
        for p,want in extra.items():assert sha(p)==want
        save(out/"inputs.json",dict(start=start,tag=tag,workers=3,sources={p.name:sha(p) for p in HERE.glob("*.py")},
             pinned={str(p):h for p,h in (PIN|extra).items()}))
        with ProcessPoolExecutor(max_workers=3) as pool:r=run(tag,out,pool)
        r["seconds"]=time.time()-start;save(out/"result.json",r);print(r,flush=True)
    except BaseException:
        (out/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8");raise


if __name__=="__main__":main()
