"""Reconcile native commands, teacher plans, held station courses and frozen weights."""
from collections import Counter,defaultdict
from statistics import mean
from common import HERE, R, RUNS, lines, read, save, sha


def pairs(old,new):
    a,b=[{r["name"]:r for r in seq} for seq in (old,new)]
    if len(a)!=100 or set(a)!=set(b):
        raise ValueError("Incomplete pairing")
    gained=sorted(n for n in a if b[n]["success"]>a[n]["success"])
    lost=sorted(n for n in a if b[n]["success"]<a[n]["success"])
    diffs={}
    for n in gained+lost:
        j=next(j for j,(aa,bb) in enumerate(zip(a[n]["moves"],b[n]["moves"])) if aa!=bb)
        diffs[n]=dict(turn=j+1,source=a[n]["moves"][j],new=b[n]["moves"][j],
            old_type=a[n]["types"][j] if "types" in a[n] else None,
            new_type=b[n]["types"][j] if "types" in b[n] else None)
    return dict(gained=gained,lost=lost,identical=sum(a[n]["moves"]==b[n]["moves"] for n in a),first=diffs)


def course_stats(rows):
    finish=Counter()
    steps=Counter()
    lengths=defaultdict(list)
    certified=fallback=0
    target_types=Counter()
    for r in rows:
        if not all(len(r[k])==r["steps"] for k in ("types","moves","stations","course","certified","fallback")):
            raise ValueError("Trace lengths differ")
        prev=None
        start=0
        for j,(k,site) in enumerate(zip(r["types"],r["stations"],strict=True)):
            if prev is not None and k!=prev:
                finish["switched"]+=1
                lengths["switched"].append(j-start)
                prev=None
            if k in "12":
                if prev is None:
                    start=j
                prev=k
                if site=="FR"[int(k)-1]:
                    finish["arrived"]+=1
                    lengths["arrived"].append(j+1-start)
                    prev=None
        if prev is not None:
            finish["terminal"]+=1
            lengths["terminal"].append(r["steps"]-start)
        steps.update(r["course"])
        target_types.update(r["types"])
        certified+=r["certified"].count("1")
        fallback+=r["fallback"].count("1")
    return dict(segments=dict(finish),mean_lengths={k:mean(v) for k,v in lengths.items()},
                descent=dict(steps),types=dict(target_types),certified=certified,fallback=fallback)


def train_rows():
    coverage={}
    for folder,label in (("TB01p","pilot"),("TB01d","fit"),("TB01d","hold")):
        rows=lines(RUNS/folder/(label+".jsonl"))
        eligible=Counter()
        missing=Counter()
        baseline=Counter()
        selected=Counter()
        for r in rows:
            best=r["trials"][r["best"]]
            if best["status"]=="SUCCESS":
                eligible[r["family"]]+=1
            else:
                missing[r["family"]]+=1
            selected["".join(str(k) for k in best["order"])]+=1
            baseline.update({str(j):int(v["status"]=="SUCCESS") for j,v in enumerate(r["trials"])})
        coverage[label]=dict(n=len(rows),with_success=dict(eligible),without_success=dict(missing),
                             total_success=sum(eligible.values()),chosen_order=selected,trial_success=baseline,
                             snapshots=sum(len(r["points"]) for r in rows))
    return coverage


def main():
    phases=("TB00","TB01p","TB01d","TB02","TB02D","TB03p","TB03t","TB04","TB04a","TB05")
    summaries={}
    for phase in phases:
        out=RUNS/phase
        summary=read(out/"summary.json")
        assert all(sha(out/name)==h for name,h in summary.pop("artifacts").items()),phase
        summaries[phase]=summary
    historical=R/"E-0021/conditional/runs/G05-u12-dev.jsonl"
    if sha(historical)!="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44":
        raise ValueError("Frozen G05 reference differs")
    rows={key:lines(RUNS/key/"episodes.jsonl") for key in ("TB00","TB02D","TB04","TB04a")}
    rows["G05"]=lines(historical)
    dev={}
    for key,seq in rows.items():
        dev[key]=dict(success=sum(r["success"] for r in seq),terminal=dict(Counter(r["status"] for r in seq)),
            families={f:sum(r["success"] for r in seq if r["family"]==f) for f in sorted({r["family"] for r in seq})})
        if key!="G05":
            dev[key]["courses"]=course_stats(seq)
    comparisons={f"{a}_{b}":pairs(rows[a],rows[b]) for a,b in
        (("TB00","TB02D"),("TB02D","TB04"),("TB04a","TB04"),("TB00","TB04"),("G05","TB04"))}
    points=lines(RUNS/"TB05/points.jsonl")
    eligible=[r for r in points if r["k"]!=0 and r["d"] is not None and r["d"]>0]
    held=dict(all_points=len(points),type_correct=sum(r["k"]==r["free_type"] for r in points),
              station_points=len(eligible),station_maps=len({r["name"] for r in eligible}))
    held["type_confusion"]={f"{k}_to_{p}":sum(r["k"]==k and r["free_type"]==p for r in points)
                            for k in range(3) for p in range(3)}
    for outcome in ("station","address"):
        scores={}
        for kind in ("plain","guarded"):
            key=f"{kind}_{outcome}"
            total=sum(r[key] for r in eligible)
            by_map=defaultdict(list)
            for r in eligible:
                by_map[r["name"]].append(r[key])
            scores[kind]=dict(correct=total,rate=total/len(eligible) if eligible else None,
                              equal_map=mean(mean(v) for v in by_map.values()) if by_map else None)
        scores["gained"]=sum(r["guarded_"+outcome] and not r["plain_"+outcome] for r in eligible)
        scores["lost"]=sum(r["plain_"+outcome] and not r["guarded_"+outcome] for r in eligible)
        held[outcome]=scores
    held["certified"]=sum(r["certified"] for r in eligible)
    held["certified_wrong"]=sum(r["certified"] and not r["guarded_station"] for r in eligible)
    held["fallback"]=sum(r["fallback"] for r in eligible)
    held["masked"]=sum(r["candidates"]<r["legal"] for r in eligible)
    held["changed"]=sum(r["guarded"]!=r["plain"] for r in eligible)
    courses=[(a,b) for row in lines(RUNS/"TB05/courses.jsonl") for a,b in zip(row["cases"][::2],row["cases"][1::2],strict=True)]
    if any(a["start"]!=b["start"] for a,b in courses):
        raise ValueError("Fixed course start differs")
    held["courses"]=dict(n=len(courses),guarded_any=sum(a["reached"] for a,b in courses),
        plain_any=sum(b["reached"] for a,b in courses),guarded_address=sum(a["same_site"] for a,b in courses),
        plain_address=sum(b["same_site"] for a,b in courses),gained=sum(a["reached"] and not b["reached"] for a,b in courses),
        lost=sum(b["reached"] and not a["reached"] for a,b in courses),
        different_prefix=sum(a["moves"]!=b["moves"] for a,b in courses))
    weights=sha(RUNS/"TB03t/step-10.pt")
    assert all(read(RUNS/p/"manifest.json")["weights"]==weights for p in ("TB04","TB04a","TB05"))
    rl=[]
    for p in ("TB03p","TB03t"):
        rr=lines(RUNS/p/"episodes.jsonl")
        assert all(r["steps"]==len(r["moves"]) and r["reward"]==r["success"]-.0005*min(r["steps"],150) for r in rr)
        rl+=rr
    rl_names={r["name"] for r in rl}
    demo_names=[{r["name"] for r in lines(RUNS/p/(k+".jsonl"))} for p,k in
                (("TB01p","pilot"),("TB01d","fit"),("TB01d","hold"))]
    assert all(not a&b for i,a in enumerate(demo_names+[rl_names]) for b in (demo_names+[rl_names])[i+1:])
    result=dict(weights=weights,phases=summaries,teacher=train_rows(),teacher_loss=read(RUNS/"TB02/support.json"),
                rl=dict(n=len(rl),unique=len(rl_names),success=sum(r["success"] for r in rl)),held=held,dev=dev,pairs=comparisons)
    save(HERE/"results.json",result)
    print({k:v["success"] for k,v in dev.items()},held["station"],held["courses"])


if __name__=="__main__":
    main()
