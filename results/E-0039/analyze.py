"""Reconcile the raw T01 episode logs and registered dev evaluations without rollouts."""
from collections import Counter
import csv
from statistics import mean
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


def train_curves():
    seen=set()
    curves=[]
    terminal=Counter()
    totals=Counter()
    first_epoch=set()
    expected=schedule(bank("train"))
    serial=0
    passes={}
    max_p=max_lp=max_tel=0.
    peak=0
    for phase in ("P01p","P01s","P03"):
        root=RUNS/phase
        for metrics in lines(root/"updates.jsonl"):
            u=metrics["update"]
            folder=root/f"u-{u:04}"
            assert read(folder/"metrics.json")==metrics
            for name,key in (("actor.pt","actor_sha256"),("resume.pt","resume_sha256"),("episodes.jsonl","episodes_sha256")):
                assert sha(folder/name)==metrics[key],folder/name
            rows=lines(folder/"episodes.jsonl")
            for r in rows:
                name=r["name"]
                assert r["serial"]==serial and name==expected[serial]
                pass_rows=passes.setdefault(serial//8000+1,{})
                assert name not in pass_rows
                pass_rows[name]=r["success"]
                serial+=1
                if r["serial"]<8000:
                    assert name not in first_epoch
                    first_epoch.add(name)
                seen.add(name)
                raw=r["success"]
                t=r["steps"]
                assert t==len(r["moves"])==len(r["old_lp"])==len(r["outside"])==len(r["shaped"])==len(r["phi"])-1
                assert r["phi"][-1]==0. and r["retained"]==min(256,t)
                f=np.asarray(r["phi"])
                shaped=GAMMA*f[1:]-f[:-1]
                shaped[-1]+=raw
                assert np.allclose(shaped,r["shaped"],rtol=0,atol=1.e-12)
                err=abs(float((GAMMA**np.arange(t))@shaped)+f[0]-GAMMA**(t-1)*raw)
                max_tel=max(max_tel,err)
                terminal[r["status"]]+=1
            assert metrics["unique"]==len(seen) and len(rows)==32
            totals.update({k:metrics[k] for k in ("steps","success","outside","collection_seconds","gpu_stage_seconds","seconds","n")})
            max_p=max(max_p,metrics["cpu_gpu_prob"]); max_lp=max(max_lp,metrics["cpu_gpu_logp"])
            peak=max(peak,metrics["reserved"])
            curves.append({k:metrics[k] for k in ("update","completed","unique","success","n","steps","kl","clip_fraction","entropy","value_mse","outside","seconds","gpu_stage_seconds","collection_seconds","changed_actions","cpu_gpu_prob","cpu_gpu_logp")})
    assert len(first_epoch)==8000 and max_tel<1.e-8
    with (HERE/"train-curve.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
    by_pass={}
    for k,rr in passes.items():
        prior=passes.get(k-1,{})
        shared=rr.keys() & prior.keys()
        by_pass[k]=dict(maps=len(rr),success=sum(rr.values()),shared_with_previous=len(shared),
                        gained=sum(rr[n]>prior[n] for n in shared),lost=sum(rr[n]<prior[n] for n in shared))
    return dict(total=dict(totals),updates=len(curves),unique=len(seen),terminal=dict(terminal),passes=by_pass,
                max_probability_discrepancy=max_p,max_logp_discrepancy=max_lp,max_telescope=max_tel,peak_bytes=peak),curves



def main():
    train,curve=train_curves()
    chosen=read(HERE/"selection.json")
    dev={};episodes={}
    for phase in ("P00","P02s","P04a","P04b","P04c","P05"):
        root=RUNS/phase
        summary=read(root/"summary.json")
        assert sha(root/"episodes.jsonl")==summary["episodes_sha256"]
        rr=lines(root/"episodes.jsonl")
        episodes[phase]=rr
        dev[phase]=dict(**summary,families={f:sum(r["success"] for r in rr if r["family"]==f) for f in sorted({r["family"] for r in rr})},
            cyclic=[r["name"] for r in rr if cycle(r)],outside=sum(r["outside"].count("1") for r in rr),
            maps_outside=sum("1" in r["outside"] for r in rr))
    winner=chosen["phase"]
    comb=[("P00",p) for p in ("P02s","P04a","P04b","P04c")]+[("P02s",p) for p in ("P04a","P04b","P04c")]+[("P05",winner)]
    paired={a+"_"+b:pairs(episodes[a],episodes[b]) for a,b in comb}
    save(HERE/"results.json",dict(train=train,dev=dev,selection=chosen,paired=paired,budget=read(HERE/"budget.json")))
    # The system Python used to create the training venv supplies matplotlib.
    import subprocess,sys
    subprocess.run([sys._base_executable,'-B',str(HERE/'plot_curves.py')],check=True)
    print({k:v["success"] for k,v in dev.items()})


if __name__=="__main__":
    main()
