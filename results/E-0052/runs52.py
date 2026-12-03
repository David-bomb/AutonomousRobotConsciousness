"""One registered E52 phase per invocation. Public deployment imports only policy_impl."""
import argparse
from concurrent.futures import FIRST_COMPLETED,ProcessPoolExecutor,wait
from datetime import datetime,timezone
from pathlib import Path
import sys,time,traceback
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common52 import *
sys.path.insert(0,str(HERE))
import collect52
import fit52


def hashes():
    own=[p for p in HERE.glob("*.py") if p.name not in ("check_oracle.py",)]
    runtime=[E47/n for n in ("guard_base.py","policy_impl.py","route_base.py","direction_base.py")]
    runtime.extend([ROOT/"results/E-0018/policy.py",BASE,*(ROOT/"maze"/(n+".py") for n in ("environment","memory","grid","interface","levels"))])
    return {p.relative_to(ROOT).as_posix():sha(p) for p in own+runtime+[HERE/"teacher52.dll"]}


def finish_summary(rr):
    return dict(n=len(rr),score=sum(r["success"] for r in rr),
                by_family={f:sum(r["success"] for r in rr if r["family"]==f) for f in sorted({r["family"] for r in rr})},
                statuses={s:sum(r["status"]==s for r in rr) for s in sorted({r["status"] for r in rr})})


def evaluate(out,pool,path,label):
    ds=dev()
    rr=stream(pool,physical,[(c,str(path),None) for c in ds],out/(label+"-dev.jsonl"))
    if label=="initial":
        ref={r["name"]:r for r in rows(E47/"runs/J03/mix.jsonl")}
        bad=[r["name"] for r in rr if any(ref[r["name"]][k]!=r[k] for k in ("success","status","steps","moves","refuels","repairs"))]
        save(out/"baseline-check.json",dict(wrong=bad,n=len(ref),reference=sha(E47/"runs/J03/mix.jsonl")))
        if bad or len(ref)!=100:raise ValueError("D00 differs from E47")
    save(out/(label+"-dev-summary.json"),finish_summary(rr));print(label,"dev",sum(r["success"] for r in rr),flush=True)
    loc=out/(label+"-audit");loc.mkdir()
    ds=fit("audit");tracks=paths(ds)
    logs=stream(pool,collect52.collect,[(c,str(path),tracks[c["name"]]["path"],str(loc),False) for c in ds],loc/"rollouts.jsonl")
    summary=finish_summary(logs)
    summary.update(early_fatal=sum(r["early_fatal"] for r in logs),blocked_only_losses=sum(r["fatal_blocked_only"] for r in logs))
    save(loc/"summary.json",summary);print(label,"audit",summary["score"],flush=True)


def limited(pool,jobs,dest,end,workers):
    # Bound in-flight maps so the clock rule still applies if the queue is large.
    pending=set();it=iter(jobs);rr=[]
    with dest.open("x",encoding="utf-8") as file:
        while True:
            while len(pending)<workers and time.time()<end:
                job=next(it,None)
                if job is None:break
                pending.add(pool.submit(collect52.collect,job))
            if not pending:break
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                r=future.result();file.write(json.dumps(r)+"\n");file.flush();rr.append(r)
    return rr


def verify_extension(tag):
    p=RUN/tag
    expected=panel()["long"][:100] if tag=="DXL-P" else panel()["long"][100:]
    assert read(p/"timing.json")["complete"] and read(p/"summary.json")["full"]
    rr=rows(p/"rollouts.jsonl")
    if len(rr)!=len(expected) or {r["name"] for r in rr}!=set(expected):raise ValueError("incomplete long panel")
    for r in rr:
        if r["k"]:
            for side in ("student","witness"):
                if sha(p/r["name"]/(side+".npz"))!=r[side+"_sha"]:raise ValueError((r["name"],side))


def gather(out,pool,tag,workers):
    if tag=="D01A":ds=fit("one");p=RUN/"D00/initial.pt"
    elif tag=="D02A":ds=fit("two");p=RUN/"D01T/student-frozen.pt"
    else:
        ds=fit("long");ds=ds[:100] if tag=="DXL-P" else ds[100:];p=RUN/"D02T/student-frozen.pt"
    tracks=paths(ds);jobs=[(c,str(p),tracks[c["name"]]["path"],str(out),True) for c in ds]
    if tag.startswith("DXL"):
        if tag=="DXL-A":verify_extension("DXL-P")
        base_t=read(RUN/"D02A/timing.json")["seconds"]
        used=0 if tag=="DXL-P" else read(RUN/"DXL-P/timing.json")["seconds"]
        estimate=(1.5*(1000/120)*base_t if tag=="DXL-P" else 1.5*9*used)+900
        left=int((HERE/"attempt-deadline.txt").read_text())-time.time()
        gate=dict(estimate=estimate,spent_pilot=used,seconds_until_deadline=left,
                  proceed=used+estimate<=3600 and left>=estimate+1200)
        save(out/"scale-gate.json",gate)
        if not gate["proceed"]:return
        rr=limited(pool,jobs,out/"rollouts.jsonl",time.time()+max(0,2700-used),workers)
    else:rr=stream(pool,collect52.collect,jobs,out/"rollouts.jsonl")
    result=finish_summary(rr);result.update(expected=len(ds),full=len(rr)==len(ds),labels_per_arm=sum(r["k"] for r in rr))
    save(out/"summary.json",result);print(tag,result,flush=True)


def execute(out,tag,pool,workers):
    save(out/"hashes.json",hashes())
    if tag=="D00":
        save(out/"split.json",panel());p=out/"initial.pt";torch.save(head().state_dict(),p);evaluate(out,pool,p,"initial")
    elif tag in ("D01A","D02A","DXL-P","DXL-A"):gather(out,pool,tag,workers)
    elif tag in ("D01P","D01T","D02T","DXL-T"):
        if tag=="DXL-T":
            verify_extension("DXL-P");verify_extension("DXL-A")
        fit52.teach(out,tag)
    elif tag=="D03":
        for side in ("student","witness"):evaluate(out,pool,RUN/"D02T"/(side+"-frozen.pt"),side)
    elif tag in ("D04P","D04T"):fit52.train_rl(out,tag,pool)
    elif tag=="D05":
        from report52 import freeze
        evaluate(out,pool,RUN/"D04T/frozen.pt","rl");freeze(tag,"rl",RUN/"D04T/frozen.pt")
    elif tag=="DXL-E":
        for side in ("student","witness","small"):evaluate(out,pool,RUN/"DXL-T"/(side+"-frozen.pt"),side)
        from report52 import freeze
        freeze(tag,"student",RUN/"DXL-T/student-frozen.pt")
    elif tag=="D07":
        from report52 import summarize
        summarize(out)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tag",choices="D00 D01A D01P D01T D02A D02T D03 D04P D04T D05 D07 DXL-P DXL-A DXL-T DXL-E".split())
    cli.add_argument("--out-id");cli.add_argument("--workers",type=int,default=3);args=cli.parse_args()
    out=RUN/(args.out_id or args.tag);out.mkdir(parents=True,exist_ok=False)
    start=time.time();done=False
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:execute(out,args.tag,pool,args.workers)
        done=True
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
    finally:
        save(out/"timing.json",dict(stage=args.tag,workers=args.workers,complete=done,
             start_utc=datetime.fromtimestamp(start,timezone.utc).isoformat(),seconds=time.time()-start))
