"""Reconcile scores, all gate outcomes, strict support, and paired native gradients."""
from collections import Counter
import numpy as np
from native import BANKS,HERE,RUNS,bank,held_names,lines,read,save,schedule,sha,split_bins

PHASES=("RB04U","RB04M","RB04J","RB05M","RB05J")
PAIRS=(("RB04U","RB04M"),("RB04U","RB04J"),("RB04M","RB04J"),("RB05M","RB05J"),("RB04J","RB05J"),("RB04M","RB05M"),("RB04U","RB05J"))

def summary(rows):
    s=Counter()
    for r in rows:s.update(r["diagnostics"])
    return dict(maps=len(rows),success=sum(r["success"] for r in rows),steps=sum(r["steps"] for r in rows),
         terminals=Counter(r["status"] for r in rows),refuels=sum(r["refuels"] for r in rows),repairs=sum(r["repairs"] for r in rows),
         sums=s,maps_with={k:sum(r["diagnostics"].get(k,0)>0 for r in rows) for k in ("gate","geometric","supported","zero","different_base","different_g05","hit")})

def compare(a,b):
    return dict(gained=[n for n in a if b[n]["success"]>a[n]["success"]],lost=[n for n in a if b[n]["success"]<a[n]["success"]],
        identical=sum(a[n]["moves"]==b[n]["moves"] for n in a),
        changed_names=[n for n in a if a[n]["moves"]!=b[n]["moves"]])

def external_held(rows):
    report={}
    for group in ("target","other","all"):
        rr=[r for r in rows if group=="all" or ((r["family"] in ("chambers","islands"))==(group=="target"))]
        counts=Counter();examples={};eligible=[]
        for r in rr:
            local=[]
            for e in r["events"]:
                a=e["base"];v=np.array(e["vote"]);cover=v.sum(1)
                s=e["stat"];counts["events"]+=1
                assert s["conflict"]==s["marginal_errors"]==0 and np.allclose(cover,e["coverage"])
                assert np.all(v[0:2]<=v[2:4]+1e-12)
                complete=v.copy();complete[:,a]+=1.-cover
                mass=complete[:,e["correct"]].sum(1)
                assert np.allclose(mass,e["score"])
                local.append(mass)
                for side,key in enumerate(("J","M")):
                    ok=cover[side]>1e-12
                    counts[key+"_zero"]+=not ok
                    counts[key+"_sensor_zero_given_prior"]+=int(not ok and cover[2+side]>0)
                    counts[key+"_unmasked_mass"]+=cover[side]
                    counts[key+"_before_sensor_mass"]+=cover[2+side]
                    counts[key+"_allowed_mass"]+=v[side,e["rank"]].sum()
                if e["gate"]:
                    counts["slots"]+=4;counts["supported_slots"]+=s["blocks"]
                    counts["effective_J_rows"]+=32*cover[0];counts["effective_M_rows"]+=32*cover[1]
                category="helpful" if mass[0]>mass[1]+1e-12 else "harmful" if mass[1]>mass[0]+1e-12 else "tied"
                counts[category]+=1
                if category not in examples:
                    examples[category]=dict(name=r["name"],step=e["step"],target=e["target"],correct=e["correct"],
                        J=mass[0],M=mass[1],J_raw=v[0].tolist(),M_raw=v[1].tolist(),gate=e["gate"])
            eligible.append(np.mean(local,axis=0))
        report[group]=dict(counts=counts,mass=np.mean(eligible,axis=0).tolist(),examples=examples)
    return report

def main():
    train=bank("train");dev=bank("dev");held=read(RUNS/"RB03H/summary.json")
    hr=lines(RUNS/"RB01P/episodes.jsonl")+lines(RUNS/"RB03H/episodes.jsonl")
    names={r["name"] for r in hr}
    assert len(hr)==len(names)==96 and names==set(held_names(split_bins(train)))
    h=external_held(hr)
    for k in h:assert np.allclose(h[k]["mass"],held[k]["mass"])
    tables={};byname={}
    for phase in PHASES:
        path=RUNS/phase/"episodes.jsonl";rr=lines(path)
        assert len(rr)==100 and {r["name"] for r in rr}=={r["name"] for r in dev}
        assert all(r["steps"]==len(r["moves"]) and set(r["moves"])<=set("01234567") for r in rr)
        table=summary(rr)
        table["families"]={f:summary([r for r in rr if r["family"]==f]) for f in sorted({r["family"] for r in rr})}
        table["target"]=summary([r for r in rr if r["family"] in ("chambers","islands")])
        table["other"]=summary([r for r in rr if r["family"] not in ("chambers","islands")])
        table["sha256"]=sha(path);assert read(RUNS/phase/"summary.json")["episodes"]==table["sha256"]
        table["seconds_inputs_to_summary"]=(RUNS/phase/"summary.json").stat().st_mtime-(RUNS/phase/"inputs.json").stat().st_mtime
        tables[phase]=table;byname[phase]={r["name"]:r for r in rr}
    paired={a+"_"+b:compare(byname[a],byname[b]) for a,b in PAIRS}
    rr=[];up=[]
    for phase in ("RB02P","RB02T"):
        rr+=lines(RUNS/phase/"episodes.jsonl");up+=lines(RUNS/phase/"updates.jsonl")
    expected=[(u,n,s) for u,block in enumerate(schedule(train),1) for n,s in block]
    assert len(rr)==384 and len(set(n for _,n,_ in expected))==384 and not names&{n for _,n,_ in expected}
    assert list(range(1,25))==[a["update"] for a in up]
    assert [(r["update"],r["sampled"]["name"],r["seed"]) for r in rr]==expected
    for r in rr:
        a,b=r["sampled"],r["control"]
        assert a["name"]==b["name"] and abs(a["reward"]-b["reward"]-r["advantage"])<1e-9
        for z in (a,b):
            reward=z["success"]+.12*np.clip((z["d_start"]-z["d_end"])/max(1,z["d_start"]),-1,1)-.0005*min(z["steps"],200)
            assert abs(reward-z["reward"])<1e-9 and len(z["moves"])==z["steps"]
    fit=dict(pairs=len(rr),updates=len(up),positive_gradients=sum(m["gradient"]>0 for m in up),first=up[0],
        changed_updates=sum(m["changed_prob"]>0 for m in up),peak=max(m["peak"] for m in up),
        max_cpu_gpu_error=max(m["cpu_cuda_error"] for m in up),decisions=sum(m["decisions"] for m in up),
        sampled=summary([r["sampled"] for r in rr]),control=summary([r["control"] for r in rr]))
    save(HERE/"results.json",dict(math=read(RUNS/"RB00/summary.json"),held=held,held_checks=h,training=fit,
       dev=tables,paired=paired,freeze=read(HERE/"freeze.json"),banks={k:v[1] for k,v in BANKS.items()}))
    print("Scores",[(k,v["success"]) for k,v in tables.items()]);print("Pilot",fit["first"])
if __name__=="__main__":main()

