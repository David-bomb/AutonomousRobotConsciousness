"""Paired observed metrics. This module does not run policies."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from common52 import BASE,DEV,E47,HERE,ROOT,RUN,read,rows,save,sha


def freeze(tag,label,weights):
    reference=RUN/tag/(label+"-dev.jsonl")
    files=[BASE,DEV,weights,reference,HERE/"policy_impl.py",HERE/"replay_dev.py",ROOT/"results/E-0018/policy.py"]
    files.extend(E47/p for p in ("policy_impl.py","guard_base.py","direction_base.py","route_base.py"))
    files.extend(ROOT/"maze"/(p+".py") for p in ("environment","memory","levels","grid","interface"))
    name="handoff-manifest.json" if tag=="D05" else "handoff-long.json"
    save(HERE/name,dict(code_and_data={f.relative_to(ROOT).as_posix():sha(f) for f in files},
         dev_reference=reference.relative_to(HERE).as_posix(),weights=weights.relative_to(HERE).as_posix(),
         run=tag,score=sum(r["success"] for r in rows(reference))))


def pair(before,after,metric="success"):
    assert before.keys()==after.keys()
    return dict(n=len(before),before=sum(bool(r[metric]) for r in before.values()),
        after=sum(bool(r[metric]) for r in after.values()),
        gained=[n for n in before if not before[n][metric] and after[n][metric]],
        lost=[n for n in before if before[n][metric] and not after[n][metric]])


def metrics(rr):
    result=dict(n=len(rr),finishes=sum(r["success"] for r in rr),terminals=dict(Counter(r["status"] for r in rr)),
                families={f:sum(r["success"] for r in rr if r["family"]==f) for f in sorted({r["family"] for r in rr})})
    if not rr or "early_fatal" not in rr[0]:return result
    bad=[r for r in rr if r["fatal"] is not None]
    fate=[r["fatal"]+1 for r in bad]
    result.update(fatal_cases=len(bad),early20=sum(r["early_fatal"] for r in bad),only_hits=sum(r["fatal_blocked_only"] for r in bad),
          before_n=sum(r["before_n"] for r in rr),before_correct=sum(r["before_optimal"] for r in rr),
          after_n=sum(r["after_n"] for r in rr),after_correct=sum(r["after_optimal"] for r in rr),
          median_tick=float(np.median(fate)) if fate else None,median_remaining=float(np.median([r["after_fatal"] for r in bad])) if bad else None,
          after_first_distinct=sum(r["first_divergence"] is not None and r["fatal"]>r["first_divergence"] for r in bad))
    return result


def gather_info(dirs):
    def group(side):
        observed={};seen=0
        for stage in dirs:
            for r in rows(RUN/stage/"rollouts.jsonl"):
                if not r["k"]:continue
                with np.load(RUN/stage/r["name"]/(side+".npz")) as z:
                    opts=z["lengths"];live=z["m"]&(opts>0);best=live&(opts==np.where(live,opts,2**30).min(1)[:,None])
                    for k,mask in zip(z["view_key"],best):
                        bits=sum(1<<int(i) for i in np.flatnonzero(mask))
                        counts=observed.setdefault(k.tobytes(),Counter());counts[bits]+=1;seen+=1
        conflicts=[];unavoidable=disjoint_pairs=0
        for k,counts in observed.items():
            masks=list(counts)
            overlap=255
            for m in masks:overlap&=m
            if not overlap:
                supported=[sum(c for m,c in counts.items() if m&(1<<i)) for i in range(8)]
                unavoidable+=sum(counts.values())-max(supported)
                disjoint_pairs+=any(a&b==0 for i,a in enumerate(masks) for b in masks[i+1:])
                conflicts.append(dict(sha=k.hex(),masks=sorted(masks)))
        return dict(n=seen,distinct=len(observed),conflicts=len(conflicts),pairwise_disjoint_groups=disjoint_pairs,
                    unavoidable_sample_errors=unavoidable,examples=conflicts[:10])
    return {s:group(s) for s in ("student","witness")}


def summarize(out):
    configs={"initial":("D00","initial"),"dagger":("D03","student"),"witness":("D03","witness"),"ppo":("D05","rl")}
    if (RUN/"DXL-E/timing.json").exists() and read(RUN/"DXL-E/timing.json")["complete"]:
        configs.update(long_dagger=("DXL-E","student"),long_witness=("DXL-E","witness"),more_small=("DXL-E","small"))
    allrows={};summary={}
    for name,(stage,tag) in configs.items():
        summary[name]={}
        for data,p in (("dev",RUN/stage/(tag+"-dev.jsonl")),("audit",RUN/stage/(tag+"-audit/rollouts.jsonl"))):
            rr=rows(p);allrows[name,data]={r["name"]:r for r in rr};summary[name][data]=metrics(rr)
    comparisons=[("initial","witness"),("initial","dagger"),("witness","dagger"),("dagger","ppo"),("initial","ppo")]
    if "long_dagger" in configs:
        comparisons += [("dagger","long_dagger"),("long_witness","long_dagger"),("more_small","long_dagger"),("ppo","long_dagger")]
    paired={}
    for a,b in comparisons:
        paired[f"{a}-{b}"]={ds:pair(allrows[a,ds],allrows[b,ds]) for ds in ("dev","audit")}
        paired[f"{a}-{b}"]["fatal20"]=pair(allrows[a,"audit"],allrows[b,"audit"],"early_fatal")
    illustrative=[]
    for primary,other in (("dagger","witness"),("witness","dagger"),("initial","dagger"),("ppo","dagger")):
        p,q=allrows[primary,"audit"],allrows[other,"audit"]
        names=sorted(n for n in p if p[n]["success"] and not q[n]["success"])
        if not names:continue
        n=names[0];r=q[n];stage,side=configs[other]
        with np.load(RUN/stage/(side+"-audit")/n/"oracle-trace.npz") as data:
            row=data["states"][r["fatal"]];mask=int(row[6]);opts=list(map(int,row[7:]))
        illustrative.append(dict(name=n,winning=primary,winning_steps=p[n]["steps"],losing=other,terminal=r["status"],
                fatal_tick=r["fatal"]+1,steps_after=r["after_fatal"],chosen=int(row[4]),oracle=opts,
                position=list(map(int,row[:2])),fuel=int(row[2]),health=int(row[3]),
                live_moving=[i for i in range(8) if mask&(1<<i) and opts[i]>0]))
    save(out/"counterexamples.json",illustrative)
    dirs=["D01A","D02A"]
    if "long_dagger" in configs:dirs+=["DXL-P","DXL-A"]
    training={d:read(RUN/d/"summary.json") for d in dirs}
    sampling={}
    for d in ("D01P","D01T","D02T",*(["DXL-T"] if "long_dagger" in configs else [])):
        with np.load(RUN/d/"student-sampling.npz") as a,np.load(RUN/d/"witness-sampling.npz") as b:
            sampling[d]=bool(np.array_equal(a["ids"],b["ids"]))
        assert sampling[d]
    rl=[r for d in ("D04P","D04T") for p in sorted((RUN/d).glob("episodes-*.json")) for r in read(p)]
    split=read(HERE/"student-split.json")
    assert len(rl)==150 and set(r["name"] for r in rl)==set(split["rl"])
    save(out/"results.json",dict(summary=summary,paired=paired,supervision=training,
        paired_sampling=sampling,labels_small=gather_info(dirs[:2]),labels_all=gather_info(dirs) if len(dirs)>2 else None,
        stochastic_rl=metrics(rl),rl_steps=sum(r["steps"] for r in rl)))
    print({k:(r["dev"]["finishes"],r["audit"]["finishes"],r["audit"]["early20"]) for k,r in summary.items()})
