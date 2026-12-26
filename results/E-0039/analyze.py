"""Reconcile the raw T01 episode logs and registered dev evaluations without rollouts."""
from collections import Counter
import csv
from statistics import mean
from choose_snapshot import verified_manifest,verified_selection
from common import GAMMA,HERE,MOVES,RUNS,bank,lines,np,read,save,schedule,sha


def cycle(r):
    if r["success"]:
        return False
    seq=r["moves"]
    for period in range(2,17):
        copies=max(4,(32+period-1)//period)
        pat=seq[-period:]
        if len(pat)!=period or not seq.endswith(pat*copies):
            continue
        if tuple(map(sum,zip(*(MOVES[int(a)].value for a in pat))))==(0,0):
            return True
    return False


def pairs(old,new):
    a,b=[{r["name"]:r for r in rr} for rr in (old,new)]
    assert len(a)==100 and set(a)==set(b)
    gained=sorted(n for n in a if b[n]["success"]>a[n]["success"])
    lost=sorted(n for n in a if b[n]["success"]<a[n]["success"])
    first={}
    for n in gained+lost:
        j=next(j for j,(aa,bb) in enumerate(zip(a[n]["moves"],b[n]["moves"])) if aa!=bb)
        first[n]=dict(step=j+1,source=a[n]["moves"][j],new=b[n]["moves"][j],
                      outside=b[n]["outside"][j]=="1",status=b[n]["status"])
    return dict(gained=gained,lost=lost,identical=sum(a[n]["moves"]==b[n]["moves"] for n in a),first=first)


def checked_updates():
    from train import target_budget
    budget=read(HERE/"budget.json")
    if budget!=target_budget():
        raise ValueError("Registered training budget differs from P01s timing")
    phases={}
    for phase,first,last in (("P01p",1,1),("P01s",2,8),("P03",9,budget["N"])):
        root=RUNS/phase
        meta=read(root/"manifest.json")
        summary=read(root/"summary.json")
        updates=lines(root/"updates.jsonl")
        if (meta["phase"]!=phase or meta["bounds"]!=[first,last]
                or [summary["first"],summary["last"]]!=[first,last]
                or summary["episodes"]!=32*(last-first+1) or summary["total"]!=32*last
                or [m["update"] for m in updates]!=list(range(first,last+1))
                or any(m["completed"]!=32*m["update"] for m in updates)):
            raise ValueError(f"Incomplete training history for {phase}")
        phases[phase]=updates
    for phase,updates in phases.items():
        for m in updates:
            folder=RUNS/phase/f"u-{m['update']:04}"
            if m!=read(folder/"metrics.json") or m["n_episodes"]!=32 or not 0<=m["success"]<=32:
                raise ValueError(f"Training log differs from update {folder}")
        if updates[-1]["unique"]!=read(RUNS/phase/"summary.json")["unique"]:
            raise ValueError(f"Wrong training coverage for {phase}")
    return phases


def checked_batch(folder,m,seen):
    for name,key in (("actor.pt","actor_sha256"),("resume.pt","resume_sha256"),("episodes.jsonl","episodes_sha256")):
        if sha(folder/name)!=m[key]:
            raise ValueError(f"Training artifact changed: {folder/name}")
    rows=lines(folder/"episodes.jsonl")
    start=(m["update"]-1)*32
    if len(rows)!=32 or [r["serial"] for r in rows]!=list(range(start,start+32)):
        raise ValueError(f"Wrong episode sequence at {folder}")
    for r in rows:
        if (r["success"]!=int(r["status"]=="SUCCESS") or r["status"] not in {"SUCCESS","BROKEN","LIMIT","EMPTY"}
                or not r["moves"] or set(r["moves"])-set("01234567") or set(r["outside"])-set("01")
                or not r["steps"]==len(r["moves"])==len(r["outside"]) or r["retained"]!=min(256,r["steps"])):
            raise ValueError(f"Invalid training record in {folder}")
    seen.update(r["name"] for r in rows)
    observed=dict(success=sum(r["success"] for r in rows),steps=sum(r["steps"] for r in rows),
                  n=sum(r["retained"] for r in rows),outside=sum(r["outside"].count("1") for r in rows),
                  max_telescope=max(r["telescoping_error"] for r in rows),unique=len(seen))
    if any(m[k]!=v for k,v in observed.items()):
        raise ValueError(f"Training counters differ from the recorded episodes at {folder}")
    return rows


def training_report(phases,registered=None):
    """Rebuild every training statistic from the same episodes used for the curves."""
    seen=set()
    roster={}
    order=[]
    curves=[]
    terminal=Counter()
    totals=Counter()
    first_epoch=set()
    serial=0
    passes={}
    max_p=max_lp=max_tel=0.
    peak=0
    for phase,updates in phases.items():
        root=RUNS/phase
        for metrics in updates:
            u=metrics["update"]
            folder=root/f"u-{u:04}"
            rows=checked_batch(folder,metrics,seen)
            for r in rows:
                name=r["name"]
                pass_rows=passes.setdefault(serial//8000+1,{})
                family=roster.setdefault(name,{"family":r["family"]})
                if r["serial"]!=serial or family["family"]!=r["family"] or name in pass_rows:
                    raise ValueError(f"Inconsistent episode order at {serial}")
                order.append(name)
                pass_rows[name]=r["success"]
                serial+=1
                if r["serial"]<8000:
                    first_epoch.add(name)
                raw=r["success"]
                t=r["steps"]
                if not (t==len(r["old_lp"])==len(r["shaped"])==len(r["phi"])-1 and r["phi"][-1]==0.):
                    raise ValueError(f"Incomplete training arrays at episode {serial}")
                f=np.asarray(r["phi"])
                shaped=GAMMA*f[1:]-f[:-1]
                shaped[-1]+=raw
                if not np.allclose(shaped,r["shaped"],rtol=0,atol=1.e-12):
                    raise ValueError(f"Wrong shaping at episode {serial}")
                err=abs(float((GAMMA**np.arange(t))@shaped)+f[0]-GAMMA**(t-1)*raw)
                max_tel=max(max_tel,err)
                terminal[r["status"]]+=1
            if metrics["unique"]!=len(seen) or len(rows)!=32 or metrics["completed"]!=serial:
                raise ValueError(f"Inconsistent training episodes at {phase}/{u}")
            totals.update({k:metrics[k] for k in ("steps","success","outside","collection_seconds","gpu_stage_seconds","seconds","n")})
            max_p=max(max_p,metrics["cpu_gpu_prob"]); max_lp=max(max_lp,metrics["cpu_gpu_logp"])
            peak=max(peak,metrics["reserved"])
            curves.append({k:metrics[k] for k in ("update","completed","unique","success","n","steps","kl","clip_fraction","entropy","value_mse","outside","seconds","gpu_stage_seconds","collection_seconds","changed_actions","cpu_gpu_prob","cpu_gpu_logp")})
    if (serial!=32*read(HERE/"budget.json")["N"] or len(first_epoch)!=8000 or max_tel>=1.e-8):
        raise ValueError("Incomplete or inconsistent training curves")
    if registered is not None and roster!={name:{"family":r["family"]} for name,r in registered.items()}:
        raise ValueError("Recorded training tasks differ from T01")
    if order!=schedule(roster)[:serial]:
        raise ValueError("Recorded training order differs from the registered shuffle")
    by_pass={}
    for k,rr in passes.items():
        prior=passes.get(k-1,{})
        shared=rr.keys() & prior.keys()
        by_pass[str(k)]=dict(maps=len(rr),success=sum(rr.values()),shared_with_previous=len(shared),
                        gained=sum(rr[n]>prior[n] for n in shared),lost=sum(rr[n]<prior[n] for n in shared))
    return dict(total=dict(totals),updates=len(curves),unique=len(seen),terminal=dict(terminal),passes=by_pass,
                max_probability_discrepancy=max_p,max_logp_discrepancy=max_lp,max_telescope=max_tel,peak_bytes=peak),curves



def train_curves():
    phases=checked_updates()
    report,curves=training_report(phases,bank("train"))
    with (HERE/"train-curve.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    return report,curves


def dev_report():
    chosen=verified_selection()
    tasks=bank("dev")
    for phase in ("P00","P02s","P05"):
        verified_manifest(phase,tasks)
    dev={};episodes={}
    for phase in ("P00","P02s","P04a","P04b","P04c","P05"):
        root=RUNS/phase
        summary=read(root/"summary.json")
        if sha(root/"episodes.jsonl")!=summary["episodes_sha256"]:
            raise ValueError(f"Changed dev log at {root}")
        rr=lines(root/"episodes.jsonl")
        episodes[phase]=rr
        dev[phase]=dict(**summary,families={f:sum(r["success"] for r in rr if r["family"]==f) for f in sorted({r["family"] for r in rr})},
            cyclic=[r["name"] for r in rr if cycle(r)],outside=sum(r["outside"].count("1") for r in rr),
            maps_outside=sum("1" in r["outside"] for r in rr))
    winner=chosen["phase"]
    comb=[("P00",p) for p in ("P02s","P04a","P04b","P04c")]+[("P02s",p) for p in ("P04a","P04b","P04c")]+[("P05",winner)]
    paired={a+"_"+b:pairs(episodes[a],episodes[b]) for a,b in comb}
    return dict(dev=dev,selection=chosen,paired=paired,budget=read(HERE/"budget.json"))


def main():
    train,curve=train_curves()
    report=dev_report()
    save(HERE/"results.json",dict(train=train,**report))
    # The system Python used to create the training venv supplies matplotlib.
    import subprocess,sys
    subprocess.run([sys._base_executable,'-B',str(HERE/'plot_curves.py')],check=True)
    print({k:v["success"] for k,v in report["dev"].items()})


if __name__=="__main__":
    main()
