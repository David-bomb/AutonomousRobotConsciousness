"""Matched predictions, true known prefix support and independent training interventions."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from common import HERE,read,write,restore,legal,q9,env,step,sha,EXTERNAL
from evidence import MODES,summary,world_fields
from controller import features

def fixed_phases(e,kind):
    saved=[]
    for world in e["maps"]:
        h=world["history"];key={"origin":"pairs","scan":"free","policy":"matches"}.get(kind)
        if key and not h[key]:continue
        for j in (0,1):
            ts=np.array(world["times"][j]);finite=ts<16000
            if finite.any():regret=ts-ts.min();opt=regret==0;soft=np.exp(-np.minimum(regret,200)/6)*finite
            else:opt=np.zeros(8);soft=np.zeros(8)
            saved.append(np.vstack((finite,opt,soft,world["gradients"])))
    return np.mean(saved,axis=0) if saved else np.zeros((5,8))

def delta(ci):
    z=np.array(ci,float)
    if not len(z):return {}
    rng=np.random.default_rng(682315)
    sims=rng.choice(z,(3000,len(z)),replace=True).mean(axis=1)
    return dict(n=len(z),mean=float(z.mean()),bootstrap_95=np.quantile(sims,[.025,.975]).tolist())

def main():
    domain=defaultdict(Counter)
    for p in (HERE/"pilot").glob("*.json"):
        r=read(p)
        if r["status"]!="measured":continue
        b=domain[r["truth"]["state"]];b["states"]+=1;b["worlds"]+=len(r["worlds"])
        b["true_prefix"]+=r["true_supported"]
        for w in r["worlds"]:
            h=w["history"];b["origin"]+=bool(h["pairs"]);b["scan"]+=bool(h["free"]);b["policy"]+=bool(h["matches"])
            b["actual_full"]+=r["actual"] in h["matches"]
    write(HERE/"pilot-domain.json",domain)
    all_summaries={};records={}
    for lane in ("fit","cal"):
        c=Counter();cm=defaultdict(Counter);diff=defaultdict(list);matches=Counter();sample_cases={};rows=[]
        timing=[];by_group=defaultdict(Counter)
        for name,geom,h in read(HERE/(lane+"-fields.json"))["files"]:
            z=read(HERE/(lane+"-fields")/(name+".json"))
            if z["status"]!="eligible":continue
            native=read(HERE/(lane+"-terminal")/(name+".json"));actual=z["true_history"];v=restore(z["view"]);own=z["native"]
            truth=world_fields("".join(r.replace("A",".") for r in native["grid"]).encode(),v,tuple(z["previous"]))
            phase=actual[1]%2;times=np.asarray(truth[0][phase]);allowed=np.asarray(z["legal"]);opts=times==times[allowed].min()
            outcomes=native["branches"];victory=outcomes[str(own)]["outcome"]=="SUCCESS"
            timing.append(z["seconds"]);c["states"]+=1;c["true_in_generator"]+=actual[:2] in z["truth"]["pairs"];c["true_in_scan"]+=actual[:2] in z["truth"]["free"]
            c["true_in_policy"]+=actual in z["truth"]["matches"];c["true_lost_if_cap_one"]+=bool(z["truth"]["free"]) and actual[:2]!=z["truth"]["free"][0]
            per_state=Counter()
            for w in z["evidence"]["maps"]:
                hs=w["history"];matches["worlds"]+=1;matches["generator"]+=bool(hs["pairs"]);matches["scan"]+=bool(hs["free"]);matches["policy"]+=bool(hs["matches"])
                per_state["raw"]+=1
                for k,kind in (("pairs","origin"),("free","scan"),("matches","policy")):per_state[kind]+=bool(hs[k])
                matches["correct_start_time"]+=any(s[:2]==actual[:2] for s in hs["matches"])
                matches["correct_full_original"]+=actual in hs["matches"]
                matches["other_history_only"]+=bool(hs["matches"]) and actual not in hs["matches"]
                matches["origin_limit"]+=hs["censored"];matches["real_w9_calls"]+=hs["policy_steps"]
            per_state["states"]+=1;per_state["additional_policy_reject"]+=per_state["policy"]<per_state["scan"]
            for g in (z["tier"],"time-"+str(actual[1])):by_group[g].update(per_state)
            pred={};row=dict(name=name,geometry=geom,target=times.tolist(),native=own,phase=phase,pred={})
            for method in MODES:
                s,n,_=z["summaries"][method];s=np.asarray(s);pooled=fixed_phases(z["evidence"],method)
                for key,f in ((method,s),(method+"/both-phases",pooled)):
                    c0=cm[key];c0["support"]+=n>0
                    score=.5*f[1]+.3*f[2]+.2*f[0]
                    a=max(allowed,key=lambda j:(score[j],j==own,-int(j))) if n else own;a=int(a)
                    gain=int(outcomes[str(a)]["outcome"]=="SUCCESS")-int(victory)
                    c0["changed"]+=a!=own;c0["terminal_gain"]+=gain>0;c0["terminal_loss"]+=gain<0
                    winnable=int(times[allowed].min())<16000;oracle=bool(winnable and opts[a])
                    c0["winnable"]+=winnable;c0["oracle"]+=oracle;c0["native_oracle"]+=bool(winnable and opts[own])
                    if n:
                        viability=float(np.square(f[0][allowed]-(times[allowed]<16000)).mean())
                        c0["viability_brier_sum"]+=viability
                    else:viability=None
                    pred[key]=(a,n,oracle,viability,gain)
                    row["pred"][key]=[a,n,oracle,viability,gain]
            for suffix in ("","/both-phases"):
                for base in ("raw","origin","scan"):
                    A=pred["policy"+suffix];B=pred[base+suffix];key=base+suffix
                    if A[1] and B[1]:
                        diff[key+"/brier"].append(A[3]-B[3]);diff[key+"/oracle"].append(int(A[2])-int(B[2]))
                    if A[0]!=B[0]:
                        cm["changes/"+key]["different"]+=1
                        if A[4]!=B[4] and ("positive" if A[4]>B[4] else "negative")+"/"+key not in sample_cases:
                            sample_cases[("positive" if A[4]>B[4] else "negative")+"/"+key]=row
            rows.append(row)
        records[lane]=rows
        all_summaries[lane]=dict(counts=c,maps=matches,methods=cm,matched={k:delta(x) for k,x in diff.items()},examples=sample_cases,
                                  by_tier_and_time=by_group,seconds_quantiles=np.quantile(timing,[0,.5,.9,1]).tolist())
    write(HERE/"prediction-summary.json",all_summaries);write(HERE/"paired-predictions.json",records)
    src=read(EXTERNAL);head=read(HERE/"return-head.json")
    model=tuple(np.asarray(head[k]) for k in ("center","scale","weights"));evidence={};comp=defaultdict(Counter);paired=defaultdict(list)
    for data in src:
        assert data["split"]=="train";r=read(HERE/"external"/(data["id"]+".json"))
        if not r["summaries"]:continue
        from common import proposals
        v,old=proposals.unpack(data["obs"]);q=q9(v,old);own=r["own"];alt=r["alternative"];outcome=r["target"]
        fields={k:(np.asarray(s["values"]),s["support"],s["phases"]) for k,s in r["summaries"].items()};rets={}
        for m in MODES:
            f,n,ph=fields[m];key=m;z=comp[key];z["supported"]+=n>0
            pref=(.5*f[1]+.3*f[2]+.2*f[0]);favor=bool(n and pref[alt]-pref[own]>.10)
            z["favor_alternative"]+=favor;z["rescue"]+=favor and outcome>0;z["loss"]+=favor and outcome<0
            if outcome and n:z["decisive_supported"]+=1;z["ordering_correct"]+=bool((pref[alt]-pref[own])*outcome>0)
            rets[m]=int(favor)*outcome
            center,scale,weight=model
            advantage=float((features(v,q,fields[m],own,alt)-center)/scale@weight) if n else 0.
            for label,minimum,cut in (("returns-light",1,.035),("returns-mid",2,.08),("returns-cautious",3,.16)):
                active=n>=minimum and advantage>=cut and f[0,alt]>=f[0,own]-.15
                cal=comp[m+"/"+label];cal["supported"]+=n>=minimum;cal["favor_alternative"]+=bool(active)
                cal["rescue"]+=bool(active and outcome>0);cal["loss"]+=bool(active and outcome<0)
                rets[m+"/"+label]=int(active)*outcome
        for m in ("raw","origin","scan"):
            for suffix in ("","/returns-light","/returns-mid","/returns-cautious"):
                paired[m+suffix].append((data["geometry"],rets["policy"+suffix]-rets[m+suffix]))
        evidence[data["id"]]=dict(geometry=data["geometry"],target=outcome,step=data["step"],returns=rets)
    comparisons={};rng=np.random.default_rng(3254)
    for k,items in paired.items():
        cluster=defaultdict(list)
        for geom,effect in items:cluster[geom].append(effect)
        vals=list(cluster.values());num=np.array([sum(v) for v in vals]);den=np.array([len(v) for v in vals])
        ix=rng.integers(len(vals),size=(3000,len(vals)));b=num[ix].sum(axis=1)/den[ix].sum(axis=1)
        comparisons[k]=dict(n=len(items),maps=len(vals),net=int(num.sum()),geometry_bootstrap_per_applicable_95=np.quantile(b,[.025,.975]).tolist())
    write(HERE/"external-effects.json",dict(counts=comp,paired=comparisons,events=evidence,
        note="Intervals resample unique geometries and retain all their applicable intervention records."))
    print("geometry diagnostics",[(x,z["maps"]["correct_full_original"],z["maps"]["policy"]) for x,z in all_summaries.items()],flush=True)
if __name__=="__main__":main()
