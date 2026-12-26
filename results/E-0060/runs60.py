"""Run one pre-registered phase from the lab root. All outputs are append-only by phase."""
import argparse,hashlib,json,sys,time,traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from common60 import DEV,G,HERE,PIN,ROOT,RUN,dev,episode,fit,panel,read,rows,save,secure,sha,stream


def dataset():
    return [(folder,r) for folder in (RUN/"FF-P",RUN/"FF-A") if (folder/"result.json").exists()
            for r in rows(folder/"maps.jsonl")]


def pair(source,target):
    left={r["name"]:r for r in source};right={r["name"]:r for r in target}
    assert len(left)==len(right)==100 and set(left)==set(right)
    both=[(left[k],r) for k,r in right.items()]
    return dict(n=len(both),base=sum(a["success"] for a,b in both),score=sum(b["success"] for a,b in both),
        gains=[b["name"] for a,b in both if b["success"]>a["success"]],
        losses=[b["name"] for a,b in both if b["success"]<a["success"]],
        changed=sum(a["moves"]!=b["moves"] for a,b in both),
        changed_original_success=sum(a["success"] and a["moves"]!=b["moves"] for a,b in both),
        by_family=dict(sorted(Counter(b["family"] for a,b in both if b["success"]).items())))


def run(tag,out,pool):
    if tag=="FF00":
        archive=G/"runs/G05-u12-dev.jsonl"
        assert sha(archive)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
        arch=rows(archive);lookup={r["name"]:r for r in arch}
        rr=stream(pool,episode,[(c,None,None) for c in dev()],out/"episodes.jsonl")
        fields=("name","family","steps","status","success","moves","refuels","repairs")
        for r in rr:assert all(r[k]==lookup[r["name"]][k] for k in fields) and r["changes"]==0
        return dict(pair=pair(arch,rr),exact=len(rr),steps=sum(r["steps"] for r in rr),archive_sha=sha(archive))
    if tag in ("FF-P","FF-A"):
        from search60 import label_case,linear
        names=panel()["train"];p=RUN/"FF-P";count=100;skip=0
        if tag=="FF-A":
            pilot=read(p/"result.json");t=pilot["seconds"];skip=100
            key=Path("projects/blind-navigation-causal/work/fatal/attempt-1/attempt.key")
            remain=key.stat().st_mtime+160*60-time.time()
            count=next((extra for extra,cap in ((2300,3600),(900,1800))
                        if 1.5*(extra/100)*t<=cap and 1.5*(extra/100)*t+2400<=remain),0)
            save(out/"decision.json",dict(extra=count,pilot_seconds=t,seconds_remaining=remain))
        cases=fit(names[skip:skip+count]) if count else []
        save(out/"panel.json",[c["name"] for c in cases]);allrows=[];start=time.time()
        with (out/"maps.jsonl").open("x",encoding="utf-8") as file:
            for i in range(0,len(cases),6):
                if tag=="FF-A" and time.time()-start>3600:break
                for r in pool.map(label_case,[(c,str(out)) for c in cases[i:i+6]]):
                    file.write(json.dumps(r)+"\n");file.flush();allrows.append(r)
        if tag=="FF-P":
            chosen=[];families=Counter();cby={c["name"]:c for c in cases}
            for r in allrows:
                if not r["success"] and families[r["family"]]<2:
                    families[r["family"]]+=1;chosen.append((cby[r["name"]],str(out)))
            stream(pool,linear,chosen,out/"linear.jsonl")
        return dict(requested=count,n=len(allrows),base=sum(r["success"] for r in allrows),
                    single=sum(r["single"] for r in allrows),double=sum(r["double"] for r in allrows))
    if tag=="FF-EX":
        from search60 import exhaust
        groups=Counter();todo=[];folders=[]
        for folder,r in dataset():
            if r["double"] and groups[r["family"]]<2:
                groups[r["family"]]+=1;todo.append(r["name"]);folders.append(str(folder))
        cases=fit(todo) if todo else [];end=time.time()+600
        report=stream(pool,exhaust,[(c,f,end) for c,f in zip(cases,folders)],out/"exhaust.jsonl")
        return dict(n=len(report),breakdown=dict(Counter(r["status"] for r in report)))
    if tag in ("FF-IP","FF-IT"):
        from training60 import imitate
        return imitate(tag,out,dataset())
    if tag=="FF-C":
        from training60 import calibrate
        return calibrate(out,pool)
    if tag in ("FF-D","FF-F"):
        base=rows(RUN/"FF00/episodes.jsonl");result={};arms=("focus","uniform") if tag=="FF-D" else ("ppo",)
        for arm in arms:
            cp=RUN/"FF-C"/(arm+".pt") if tag=="FF-D" else RUN/"FF-RT/frozen.pt"
            rr=stream(pool,episode,[(c,str(cp),None) for c in dev()],out/(arm+".jsonl"))
            result[arm]=dict(weights_sha=sha(cp),episodes_sha=sha(out/(arm+".jsonl")),**pair(base,rr))
        if tag=="FF-D":result["paired_focus_vs_uniform"]=pair(rows(out/"uniform.jsonl"),rows(out/"focus.jsonl"))
        else:result["paired_ppo_vs_focus"]=pair(rows(RUN/"FF-D/focus.jsonl"),rr)
        return result
    if tag in ("FF-RP","FF-RT"):
        from training60 import rl
        return rl(tag,out,pool)
    raise ValueError(tag)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices="FF00 FF-P FF-A FF-EX FF-IP FF-IT FF-C FF-D FF-RP FF-RT FF-F".split())
    args=parser.parse_args();tag=args.phase;out=RUN/tag;out.mkdir(parents=True,exist_ok=False);start=time.time()
    try:
        extra={ROOT/"results/E-0052/oracle52.py":"140cbcd74aa8c3cc92b107b59d1b4de739c2b9d16f1f07ce2ab6072799d1dc0a",
               ROOT/"results/E-0052/teacher52.dll":"d340b5a82bd8435c7eed6e53c68ef473008b63dc6475d5bac609b7ae1c8edb9c"}
        for p,want in extra.items():assert sha(p)==want
        save(out/"inputs.json",dict(start=start,tag=tag,workers=3,sources={p.name:sha(p) for p in HERE.glob("*.py")},
            pinned={str(p):h for p,h in (PIN|extra).items()}))
        with ProcessPoolExecutor(max_workers=3) as pool:r=run(tag,out,pool)
        r["seconds"]=time.time()-start;save(out/"result.json",r);print(json.dumps(r),flush=True)
    except BaseException:
        (out/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8");raise


if __name__=="__main__":main()
