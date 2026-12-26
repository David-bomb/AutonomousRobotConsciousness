"""Geometry controls and native single-target counterfactuals held out on T01."""
from collections import Counter,defaultdict
import copy
from functools import lru_cache
import time
import numpy as np
from run import OUT,bank,split,read,save,append,rows,pool,sha,cached,Environment,Status,BlindView,MOVES,Policy,outcome
from policy_impl import rule,MODES
import placement71 as old
from maze.grid import destination,wave

def oracle(job):
    case=job;level=case[2];grid=np.array([list(r) for r in level.grid]);w=grid.shape[1]
    fs=np.flatnonzero(grid=="F");rs=np.flatnonzero(grid=="R")
    start=level.start[1]*w+level.start[0];goal=level.goal[1]*w+level.goal[0]
    sites=np.ascontiguousarray(np.r_[goal,fs,rs],np.int32)
    types=np.ascontiguousarray(np.repeat([0,1,2],[1,len(fs),len(rs)]),np.int32)
    board=grid!="#";prob,facts,_,_=old.analyze(board,start,sites,types,[start])
    pi,flags,_=rule(board,sites,types,[start],0)
    approx,_,_=rule(board,sites,types,[start])
    weight=float((prob*(flags==0)).sum())
    counts={str(bit):int(((prob>0)&((flags&bit)>0)).sum()) for bit in (1,2,4,8,16,32,64)}
    return dict(name=level.title,family=case[1],N=int(board.sum()),start=start,pi=float(pi[0]),stratified=float(approx[0]),
                old_positive=bool(facts[0,0]>0 and facts[0,4]>=10 and np.isfinite(facts[0,1])),acceptance=weight,
                old_orders=int((prob>0).sum()),admitted_orders=int(((prob>0)&(flags==0)).sum()),rejected=counts)
def AM01():
    cases=bank("T01");names=split()["oracle"];allrows=[]
    with pool() as ex:
        for v in ex.imap(oracle,[cases[n] for n in names]):append("AM01-oracle.jsonl",v);allrows.append(v)
    pi=np.array([r["pi"] for r in allrows]);err=np.abs(pi-[r["stratified"] for r in allrows])
    frac=[r["acceptance"] for r in allrows];net=cached("before.pt");p=Policy(net);timing=[]
    for n in names[:16]:
        env=Environment(cases[n][2]);v=BlindView.observe(env.view);t=time.perf_counter_ns();_,_,stats=p.inputs(v)
        timing.append(dict(name=n,ms=(time.perf_counter_ns()-t)/1e6,worlds=stats[-1]))
    ms=[t["ms"] for t in timing]
    def errstat(x):return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))
    summary=dict(maps=len(names),positive=sum(r["old_positive"] and r["acceptance"]>0 for r in allrows),
                 acceptance_mean=np.mean(frac),acceptance_min=min(frac),excluded_mass_maps=sum(f<1-1e-10 for f in frac),
                 abs_error=errstat(err),rel_error=errstat(err/pi),timing=timing,p95_ms=float(np.percentile(ms,95)))
    save("AM01-summary.json",summary)
    assert summary["p95_ms"]<=500,"registered cost limit exceeded"
def pick(a):
    return int(np.argmax(a)) if a.sum()>0 else -1
def run_map(case):
    env=Environment(case[2]);net=cached("before.pt");p=Policy(net);legacy=Policy(net,"old");moves=[]
    @lru_cache(maxsize=256)
    def base(v):return MOVES.index(legacy(v))
    rr=[];shard={};chosen=None
    for_fields={}
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);b=base(v);step=env.steps
        if step in (0,1,3,7,15,31):
            x,bl,details=p.inputs(v,True);dd=details["previous"];outputs=details["modes"];raw=details["raw"]
            sites=dd["sites"];types=dd["types"];w=len(v.memory[0]);y,xp=v.position[1],v.position[0];pos=y*w+xp
            row=dict(name=case[2].title,family=case[1],step=step,position=pos,sites=sites.tolist(),types=types.tolist(),
                     starts=dd["starts"].tolist(),world_ids=[z[4] for z in dd["laws"]],covered=bool(outputs),targets=[],unreachable=0,modes={})
            if outputs:
                ref=outputs["old"]["target"];maxerr=float(abs(outputs["fixed"]["target"]-ref).max())
                row["marginal_error"]=maxerr
                row["total_error"]=max(abs(z["target"].sum()-1.) for z in outputs.values())
                assert maxerr<1e-8 and row["total_error"]<1e-8
                for m,z in outputs.items():
                    row["modes"][m]=dict(target=z["target"].tolist(),votes=z["votes"].tolist(),ess=z["ess"],fallback=z["fallback"],
                                          missing=z["missing"],n_missing=z["n_missing"],worlds=z["worlds"].tolist())
                changed=[]
                for t,site in enumerate(sites):
                    if ref[t]<=1e-12 or site==pos:continue
                    target=(int(site%w),int(site//w))
                    if target not in for_fields:for_fields[target]={q:d for q,d,_ in wave(env.level.grid,[target])}
                    field=for_fields[target]
                    if v.position not in field:row["unreachable"]+=1;continue
                    optimal=[a for a,m in enumerate(MOVES) if (q:=destination(env.level.grid,v.position,m)) is not None and field.get(q,-1)+1==field[v.position]]
                    assert optimal
                    commands={m:pick(z["unit"][t]) for m,z in outputs.items()}
                    info=dict(t=t,site=int(site),type=int(types[t]),true=optimal,commands=commands,p0=ref[t],
                              assigned={m:z["unit"][t].tolist() for m,z in outputs.items()})
                    row["targets"].append(info)
                    if min(commands["old"],commands["fixed"])>=0 and commands["old"]!=commands["fixed"]:changed.append(info)
                if chosen is None and changed:
                    best=max(changed,key=lambda t:t["p0"]);chosen=(copy.deepcopy(env),best)
                stem=f"{case[2].title}-{step}_"
                for k in ("pi","flags","prior","origin","masks"):shard[stem+k]=raw[k]
                shard[stem+"geometry"]=np.stack([z[5] for z in dd["laws"]])
                shard[stem+"visit"]=dd["evidence"]
            rr.append(row)
        moves.append(b);env.step(MOVES[b])
    native=outcome(case,env,moves);fork=None
    if chosen:
        root,t=chosen;branch={}
        for m in ("old","fixed"):
            e=copy.deepcopy(root);initial=t["commands"][m];path=[initial];e.step(MOVES[initial])
            while e.status is Status.RUNNING:
                cmd=base(BlindView.observe(e.view));e.step(MOVES[cmd]);path.append(cmd)
            branch[m]=dict(status=e.status.name,success=int(e.status is Status.SUCCESS),steps=e.steps-root.steps,moves="".join(map(str,path)),
                          refuels=e.refuels-root.refuels,repairs=e.repairs-root.repairs)
        fork=dict(name=native["name"],family=native["family"],step=root.steps,site=t["site"],type=t["type"],true=t["true"],p0=t["p0"],
                  shared_prefix=native["moves"][:root.steps],branches=branch)
    return native,rr,shard,fork
def summarize():
    rr=rows(OUT/"AM02-snapshots.jsonl");native=rows(OUT/"AM02-base.jsonl")
    forks=rows(OUT/"AM02-forks.jsonl") if (OUT/"AM02-forks.jsonl").is_file() else []
    def section(k):
        vals=defaultdict(list);counts=Counter()
        for row in rr:
            subset=[t for t in row["targets"] if k is None or t["type"]==k]
            if not subset:continue
            counts["snapshots"]+=1;counts["targets"]+=len(subset)
            metrics=defaultdict(list)
            for t in subset:
                a=t["commands"]
                metrics["different"].append(min(a["old"],a["fixed"])>=0 and a["old"]!=a["fixed"])
                metrics["lost_advice"].append(a["old"]>=0 and a["fixed"]<0)
                for m in MODES:metrics[m].append(a[m] in t["true"])
            vals[row["name"]].append({n:float(np.mean(z)) for n,z in metrics.items()})
        means={n:float(np.mean([np.mean([s[n] for s in xs]) for xs in vals.values()])) for n in ("different","lost_advice",*MODES)} if vals else {}
        return dict(maps=len(vals),snapshots=counts["snapshots"],targets=counts["targets"],means=means)
    cv=[z for z in rr if z["covered"]];j=[z for z in cv if z["modes"]["fixed"]["fallback"]]
    fw=[z["name"] for z in forks if z["branches"]["fixed"]["success"]>z["branches"]["old"]["success"]]
    fl=[z["name"] for z in forks if z["branches"]["fixed"]["success"]<z["branches"]["old"]["success"]]
    save("AM02-summary.json",dict(maps=len(native),snapshots=len(rr),covered=len(cv),empty_panels=len(rr)-len(cv),fixed_fallback=len(j),
                                  partial=sum(v["modes"]["fixed"]["missing"]>0 for v in cv),unreachable=sum(v["unreachable"] for v in rr),
                                  max_error=max((v["marginal_error"] for v in cv),default=0),max_total_error=max((v["total_error"] for v in cv),default=0),
                                  modes={m:dict(mean_ess=float(np.mean([v["modes"][m]["ess"] for v in cv])),fallback=sum(v["modes"][m]["fallback"] for v in cv),
                                                missing_mass=float(np.mean([v["modes"][m]["missing"] for v in cv]))) for m in MODES},
                                  sections={n:section(k) for n,k in (("all",None),("B",0),("F",1),("R",2))},
                                  forks=len(forks),wins=fw,losses=fl,all_maps=(len(fw)-len(fl))/len(native),
                                  selected=(len(fw)-len(fl))/len(forks) if forks else None))
def AM02():
    names=split()["diagnostic"];cases=bank("T01")
    with pool() as ex:
        for start in range(0,len(names),8):
            group=names[start:start+8];shard={}
            for n,(native,rr,arrays,fork) in zip(group,ex.imap(run_map,[cases[n] for n in group]),strict=True):
                assert n==native["name"];append("AM02-base.jsonl",native)
                for z in rr:append("AM02-snapshots.jsonl",z)
                if fork:append("AM02-forks.jsonl",fork)
                shard.update(arrays)
            f=OUT/f"AM02-fields-{start:03}.npz";np.savez_compressed(f,**shard)
            append("AM02-shards.jsonl",dict(names=group,file=f.name,sha256=sha(f)))
            print("AM02",start+len(group),flush=True)
    summarize()
