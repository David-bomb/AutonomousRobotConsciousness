"""S01, S02 and S04 complete E18-dev trips. Per-map memoization only for pure observations."""
from collections import Counter
import multiprocessing as mp
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import time
from actor66 import BlindView, MOVES, PERM, Orbit, choose, initial, legal_moves, np, read_model, sha
from common66 import HERE,REFS,RUNS,Status,bank,begin,env_for,lines,read,record,secure,setup,write


def diagnose(scores):
    ms=[s==s.max() for s in scores]
    first=[choose(s,g) for g,s in enumerate(scores)]
    probs=np.exp(scores-scores.max(1,keepdims=True));probs=probs/probs.sum(1,keepdims=True)
    maskchange=any(not np.array_equal(ms[0],m) for m in ms)
    return dict(p_range=float(np.ptp(probs,axis=0).max()),difference=len(set(first))>1,
          maximum_sets_differ=maskchange,only_tie_choice=not maskchange and len(set(first))>1,
          ties=[int(m.sum()) for m in ms],near_ties=[int((z>=z.max()-1.e-6).sum()) for z in scores],
          actions=first)


def ride(row,orbit,frames,order,diagnostic=False):
    env=env_for(row);moves=[];ties=[];near=[];diagnostics=[];start=time.perf_counter();old=orbit.calls
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);z=orbit.combined(v,frames)
        if diagnostic and env.steps%8==0:
            s=np.stack([orbit.score(v,g) for g in range(8)])
            diagnostics.append(dict(step=env.steps,**diagnose(s)))
        a=choose(z,order)
        ties.append(str(int((z==z.max()).sum())))
        near.append(str(int((z>=z.max()-1e-6).sum())))
        moves.append(str(a));env.step(MOVES[a])
    return dict(name=row["name"],family=row["family"],status=env.status.name,
            success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,repairs=env.repairs,
            moves="".join(moves),ties="".join(ties),near="".join(near),diagnostic=diagnostics,
            seconds=time.perf_counter()-start,frame_evaluations=orbit.calls-old)


def variants(job):
    row,engine,phase=job;net=initial();orbit=Orbit(net,engine);out={}
    if phase=="S01":
        for g in range(8):out[f"{engine}-g{g}"]=ride(row,orbit,(g,),g,g==0)
    else:
        out[f"{engine}-C4"]=ride(row,orbit,range(4),0)
        orbit=Orbit(net,engine)
        for h in range(8):out[f"{engine}-D4-h{h}"]=ride(row,orbit,range(8),h)
    return out


def single(job):
    row,source,tag=job;net,width=read_model(source)
    orbit=Orbit(net);r=ride(row,orbit,range(width),0)
    return {tag:r}


def summary(rows,reference):
    gains=[];losses=[];changed=[];stops=Counter();families=Counter();success_steps=0;ties=near=n=0
    for r in rows:
        k=r["name"];ref=reference[k]
        if r["success"] and not ref["success"]:gains.append(k)
        if not r["success"] and ref["success"]:losses.append(k)
        if r["moves"]!=ref["moves"]:changed.append(k)
        stops[r["status"]]+=1
        if r["success"]:families[r["family"]]+=1;success_steps+=r["steps"]
        ties+=sum(x!="1" for x in r["ties"]);near+=sum(x!="1" for x in r["near"]);n+=r["steps"]
    return dict(score=stops["SUCCESS"],stops=stops,families=families,success_steps=success_steps,
                commands=n,ties=ties,near_ties=near,gains=sorted(gains),losses=sorted(losses),changed=sorted(changed),
                seconds=sum(r["seconds"] for r in rows),frame_evaluations=sum(r["frame_evaluations"] for r in rows))


def fold(out):
    index={p.stem:{r["name"]:r for r in lines(p)} for p in out.glob("*.jsonl")}
    assert all(len(tab)==100 for tab in index.values())
    result={}
    if out.name in ("S01","S02"):
        for engine in ("I","G"):
            secure(REFS[engine]);ref={r["name"]:r for r in lines(REFS[engine])}
            for tag,table in sorted(index.items()):
                if tag.startswith(engine+"-"):result[tag]=summary(table.values(),ref)
            if out.name=="S01":
                zero=index[f"{engine}-g0"]
                terms=("moves","status","steps","refuels","repairs")
                assert not any(any(r[k]!=ref[n][k] for k in terms) for n,r in zero.items())
            tags=[f"{engine}-g{i}" for i in range(8)] if out.name=="S01" else [f"{engine}-D4-h{i}" for i in range(8)]
            panels=[index[t] for t in tags]
            scores=[result[t]["score"] for t in tags]
            common=dict(scores=scores,minimum=min(scores),maximum=max(scores),mean=float(np.mean(scores)),
                        any_success=sum(any(p[n]["success"] for p in panels) for n in ref),
                        all_success=sum(all(p[n]["success"] for p in panels) for n in ref))
            if out.name=="S01":
                obs=[d for r in panels[0].values() for d in r["diagnostic"]]
                common["common_views"]=dict(n=len(obs),different=sum(d["difference"] for d in obs),
                       maximum_sets_differ=sum(d["maximum_sets_differ"] for d in obs),
                       only_tie_choice=sum(d["only_tie_choice"] for d in obs),max_probability_range=max(d["p_range"] for d in obs))
            else:
                effects={}
                for h,tab in enumerate(panels):
                    key=tags[h];effects[key]=summary(tab.values(),panels[0])
                    for n,r in tab.items():
                        base=panels[0][n]
                        if r["moves"]==base["moves"]:continue
                        j=next(j for j,(a,b) in enumerate(zip(r["moves"],base["moves"])) if a!=b)
                        assert r["ties"][j]!="1" and r["ties"][j]==base["ties"][j]
                common["order_vs_h0"]=effects
            result[engine+"-aggregate"]=common
    else:
        n=read(HERE/"budget.json")["N"]
        choices=[]
        for arm,base_tag,zero in (("F","I-g0","S01"),("G","I-D4-h0","S02")):
            before={r["name"]:r for r in lines(RUNS/zero/f"{base_tag}.jsonl")}
            if arm=="G":choices.append((summary(before.values(),before),0,RUNS/"S00/initial-D4.pt",RUNS/zero/f"{base_tag}.jsonl"))
            for k in (n//2,n):
                tag=f"{arm}-{k}";result[tag]=summary(index[tag].values(),before)
                if arm=="G":choices.append((result[tag],k,RUNS/"S03t-G"/f"u-{k:05d}.pt",out/f"{tag}.jsonl"))
        result["final_G_vs_F"]=summary(index[f"G-{n}"].values(),index[f"F-{n}"])
        s,count,path,ref=min(choices,key=lambda c:(-c[0]["score"],c[0]["success_steps"],c[1]))
        (out/"selected.pt").write_bytes(path.read_bytes())
        write(out/"selection.json",dict(count=count,score=s["score"],weights=sha(path),source=path.relative_to(HERE).as_posix(),
                                       reference=ref.relative_to(HERE).as_posix(),trace_sha=sha(ref)))
    write(out/"summary.json",result)


def main(phase):
    assert phase in ("S01","S02","S04")
    out=begin(phase,["evaluate66.py","gate66.py"]);rows=bank("dev")
    if phase=="S02":assert read(RUNS/"S01/summary.json")["G-g0"]["score"]==63
    with mp.get_context("spawn").Pool(3,initializer=setup) as pool:
        if phase in ("S01","S02"):
            jobs=[(row,engine,phase) for engine in ("I","G") for row in rows]
            stream=pool.imap_unordered(variants,jobs)
        else:
            n=read(HERE/"budget.json")["N"]
            jobs=[(row,RUNS/f"S03t-{arm}"/f"u-{k:05d}.pt",f"{arm}-{k}") for arm in "FG" for k in (n//2,n) for row in rows]
            stream=pool.imap_unordered(single,jobs)
        for i,bundle in enumerate(stream,1):
            for tag,r in bundle.items():record(out/f"{tag}.jsonl",r)
            if i%50==0:print(phase,i,len(jobs),flush=True)
    fold(out)
    if phase=="S04":
        from gate66 import equivariance,synthetic
        net,width=read_model(out/"selected.pt")
        f=bank("fit")[0];v=BlindView.observe(env_for(f).view)
        checks,timing=equivariance(net,[*synthetic(),v])
        write(out/"equivariance.json",dict(checks=checks,cold_seconds=timing))


if __name__=="__main__":
    import sys
    main(sys.argv[1])
