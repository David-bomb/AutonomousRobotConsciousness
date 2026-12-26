"""Reconcile both complete arms, write the registered selection and raw-file manifest."""
from collections import Counter
import csv
import os
from engine import HERE,OLD,RUNS,WIT_HASH,base,c,np,read,save,serial_order,sha,torch


def training(arm,n,order):
    stages=[Counter() for _ in range(4)]
    totals=Counter()
    curves=[]
    archive={}
    episodes=[]
    rng=np.random.default_rng(5503)
    maxerr=0.
    peak=0
    for u in range(1,n+1):
        phase=("RV01" if u==1 else "RV02")+arm
        if arm=="R" and u>=97:
            phase="RV02R1"
        folder=RUNS/phase/f"u-{u:04}"
        m=read(folder/"metrics.json")
        for file,key in (("actor.pt","actor"),("resume.pt","resume"),("episodes.jsonl","episodes"),("indices.json","indices")):
            assert sha(folder/file)==m[key+"_sha256"]
        archive[str(folder.relative_to(HERE))]={key:m[key+"_sha256"] for key in ("actor","resume","episodes","indices")}
        rows=c.lines(folder/"episodes.jsonl")
        assert len(rows)==16 and m["adam_steps"]==8*u
        stage=(u-1)//(n//4)
        summary=Counter()
        weight=[]
        for j,r in enumerate(rows,(u-1)*16):
            fraction=(.875,.625,.375,0.)[stage] if arm=="R" and j%4 else 0
            assert r["name"]==order[j] and r["serial"]==j and r["depth"]==fraction
            k=len(r["prefix"])
            assert k==min(r["witness_length"]-1,int(fraction*r["witness_length"]))
            t=r["steps"]
            assert t==len(r["moves"])==len(r["old_lp"])==len(r["shaped"])==len(r["phi"])-1
            assert r["boundary"]["steps"]==k and r["physical_steps"]==t+k and r["phi"][-1]==0.
            f=np.array(r["phi"])
            shaped=c.GAMMA*f[1:]-f[:-1]
            shaped[-1]+=r["success"]
            assert np.allclose(shaped,r["shaped"],rtol=0,atol=1.e-12)
            nt=r["retained"]
            assert nt==min(256,t)
            weight.extend([t/nt]*nt)
            episodes.append((j,r["name"],stage,k,r["success"],t))
            summary.update(dict(episodes=1,success=r["success"],prefix=k,tail=t,retained=nt,physical=k+t,
                standard=k==0,standard_success=r["success"]*(k==0),advanced=k>0,advanced_success=r["success"]*(k>0)))
        # Replay E39's float32 GPU normalization before the float64 sampling distribution.
        w=torch.tensor(weight,dtype=torch.float32,device="cuda")
        p=(w/w.mean()).cpu().numpy().astype(np.float64)
        p/=p.sum()
        samples=read(folder/"indices.json")
        assert len(samples)==2 and all(np.array_equal(rng.choice(len(w),512,replace=True,p=p),xs) for xs in samples)
        assert summary["success"]==m["success"] and summary["tail"]==m["tail"] and summary["prefix"]==m["prefix"]
        summary.update(adam_steps=8,sampled=1024,collection_seconds=m["collection_s"],optimization_seconds=m["optimizer_s"])
        totals.update(summary)
        stages[stage].update(summary)
        peak=max(peak,m["peak"])
        maxerr=max(maxerr,m["cpu_cuda_prob"])
        curves.append(dict(arm=arm,update=u,stage=stage+1,**summary))
    return dict(total=totals,quarters=stages,peak_reserved=peak,max_cpu_cuda_prob=maxerr),curves,archive,episodes


def pairs(old,new):
    a,b=[{r["name"]:r for r in rows} for rows in (old,new)]
    assert len(a)==100 and set(a)==set(b)
    return dict(gained=sorted(k for k in a if b[k]["success"]>a[k]["success"]),
                lost=sorted(k for k in a if b[k]["success"]<a[k]["success"]),
                identical=sum(a[k]["moves"]==b[k]["moves"] for k in a))


def main():
    n=read(HERE/"budget.json")["N"]
    order=serial_order()
    assert len(set(order[:n*16]))==n*16
    archive={};curve=[];summaries={};episodes={}
    for arm in "AR":
        summaries[arm],cc,aa,episodes[arm]=training(arm,n,order)
        archive.update(aa)
        curve.extend(cc)
    train_pairs={}
    for (j,name,stage,zero,aw,at),(j2,name2,stage2,k,rw,rt) in zip(episodes["A"],episodes["R"],strict=True):
        assert (j,name,stage,zero)==(j2,name2,stage2,0)
        group=f"Q{stage+1}-"+("prefix" if k else "both-A")
        res=train_pairs.setdefault(group,Counter())
        res.update(dict(n=1,A=aw,R=rw,gained=rw>aw,lost=rw<aw,A_tail=at,R_tail=rt,R_prefix=k))
    with (HERE/"train-curve.csv").open("w",encoding="utf-8",newline="") as f:
        dw=csv.DictWriter(f,fieldnames=curve[0].keys());dw.writeheader();dw.writerows(curve)
    save(HERE/"archive-manifest.json",dict(root=str(HERE),T01=c.BANKS["train"][1],witness=WIT_HASH,updates=archive))
    data={};dev={}
    for phase in ("RV00","RV03A","RV03R"):
        root=RUNS/phase
        dev[phase]=read(root/"summary.json")
        assert dev[phase]["episodes"]==sha(root/"episodes.jsonl")
        rows=c.lines(root/"episodes.jsonl")
        dev[phase].update(families={f:sum(r["success"] for r in rows if r["family"]==f) for f in sorted({r["family"] for r in rows})},
            terminal=dict(Counter(r["status"] for r in rows)))
        data[phase]=rows
    chosen="RV03R" if dev["RV03R"]["success"]>dev["RV03A"]["success"] else "RV03A"
    meta=read(RUNS/chosen/"inputs.json")
    candidate=dict(phase=chosen,score=dev[chosen]["success"],weight=meta["weight"],weights_sha256=meta["sha256"],
        reference=str((RUNS/chosen/"episodes.jsonl").relative_to(HERE)),reference_sha256=dev[chosen]["episodes"],
        dev=c.BANKS["dev"][1],code_lock=sha(HERE/"code-lock.json"))
    assert sha(HERE/candidate["weight"])==candidate["weights_sha256"]
    save(HERE/"selection.json",candidate)
    paired={a+"_"+b:pairs(data[a],data[b]) for a,b in (("RV00","RV03A"),("RV00","RV03R"),("RV03A","RV03R"))}
    save(HERE/"results.json",dict(budget=read(HERE/"budget.json"),train=summaries,train_pairs=train_pairs,
                                 dev=dev,paired=paired,chosen=candidate))
    print(candidate,flush=True)


if __name__=="__main__":
    main()
