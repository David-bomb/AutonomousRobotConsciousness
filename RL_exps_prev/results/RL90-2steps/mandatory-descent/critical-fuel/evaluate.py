from collections import Counter
from math import comb
import hashlib,json
import numpy as np
from common import HERE,read,write,sha,rows,restore
from control import ridge,risk,terminal_x

def gate_diagnostics(params):
    h=params["terminal_head"]
    if h is None:return None
    xs=[];ys=[];ws=[];geo=[]
    for i in range(233,241):
        for rr in rows(i):
            z=read(HERE/f"returns-{i}"/(rr["name"]+".json"))
            for event,pair in zip(z["events"],z["routes"]):
                geo.append(rr["geometry"]);xs.append(event["x"]);ws.append(1/len(z["events"]))
                ys.append(int(pair[1]["status"]=="SUCCESS")-int(pair[0]["status"]=="SUCCESS"))
    xs=np.asarray(xs);ys=np.asarray(ys);ws=np.asarray(ws);geo=np.asarray(geo)
    counts={}
    for mode in ("in_training","leave_one_geometry_out"):
        ct=Counter()
        for key in set(geo):
            mask=geo==key;model=h if mode=="in_training" else ridge(xs[~mask],ys[~mask],ws[~mask])
            for x,y in zip(xs[mask],ys[mask]):
                ok=risk(x,model)>0;k="allow/" if ok else "reject/";ct[k+("rescue" if y>0 else "loss" if y<0 else "same")]+=1
        counts[mode]=ct
    return counts

def add(parts):
    c=Counter()
    for v in parts:c.update(v)
    return dict(c)

def mechanisms(cases):
    counts=Counter();changed=[]
    for e in cases:
        b,a=(s=="SUCCESS" for s in e["statuses"])
        if b==a:continue
        k="rescue" if a else "loss";counts[k]+=1
        old,new=e["next"];f=e["gauge"][0]
        counts[k+"/F_direction_corrected"]+=old[0]!=f-1 and new[0]==f-1
        counts[k+"/F_direction_spoiled"]+=old[0]==f-1 and new[0]!=f-1
        bF,aF=(s["F"] for s in e["first"])
        counts[k+"/F_arrival_changed"]+=bF!=aF
        r=e.get("next_repair",e.get("after"));counts[k+"/later_R_changed"]+=r[0]!=r[1]
        changed.append(e)
    return dict(counts=counts,examples=changed)

def main():
    cohorts={}
    for nm,indices in {"teacher":range(201,217),"self":range(217,229),"calibration":range(229,233)}.items():
        cohorts[nm]=dict(samples=add(read(HERE/f"samples-{i}.json")["counts"] for i in indices),
                          ledger=add(read(HERE/f"data-audit-{i}.json")["counts"] for i in indices))
    terminal=read(HERE/"terminal-fit.json")
    choice=read(HERE/"choice.json") if (HERE/"choice.json").is_file() else terminal
    term_audit=[read(HERE/f"terminal-audit-{i}.json") for i in range(233,241)]
    stages={}
    for i in (103,101,102):
        p=HERE/f"trips-{i}.json"
        if not p.is_file():continue
        z=read(p);audit=read(HERE/f"api-{i}.json")
        c={m:dict(v["counts"],gained=len(v["gains"]),lost=len(v["losses"]),net=v["net"],mechanisms=mechanisms(e for e in audit["cases"] if e["method"]==m)) for m,v in z["methods"].items()}
        against={}
        if "main" in c:
            for k in ("w9","grammar","native","slope"):
                rec=z["pairs"]["main|"+k];g,l=len(rec["gains"]),len(rec["losses"]);n=g+l
                p_exact=min(1.,2*sum(comb(n,j) for j in range(min(g,l)+1))/(2**n)) if n else 1.
                against[k]=dict(gains=g,losses=l,net=g-l,exact_two_sided_discordance=p_exact)
        canon=hashlib.sha256();filtered=[]
        for row in rows(i):
            raw=read(HERE/f"trips-{i}"/(row["name"]+".json"))
            for method,route in sorted(raw["chosen"].items()):
                tr=raw["routes"][route];e=[row["geometry"],method,tr["actions"],tr["status"],tr["end"]]
                canon.update(json.dumps(e,separators=(",",":")).encode()+b"\n")
            if "slope" in raw["chosen"] and raw["chosen"]["slope"]!=raw["chosen"]["main"]:
                slope,main=[raw["routes"][raw["chosen"][k]] for k in ("slope","main")]
                step=next(t for t,(a,b) in enumerate(zip(slope["actions"],main["actions"])) if a!=b)
                event=next(e for e in slope["overrides"] if e["step"]==step)
                assert int(main["actions"][step])==event["own"]
                prob=np.asarray(event["probabilities"])
                x=terminal_x(restore(event["obs"]),tuple(event["old"]),prob,event["chosen"],event["own"])
                score=risk(x,choice["terminal_head"]);assert score<=0
                filtered.append(dict(name=row["name"],step=step+1,score=score,p_chosen=float(prob[event["chosen"]]),p_w9=float(prob[event["own"]]),
                    F=[main["first"]["F"],slope["first"]["F"]],later_R=[main["after"],slope["after"]],statuses=[main["status"],slope["status"]]))
        stages[str(i)]=dict(methods=c,public=audit["counts"],main_against=against,gate_disagreements=filtered,source=sha(p),canonical_action_and_terminal_sha=canon.hexdigest())
    cold=[stage["methods"]["main"]["net"] for i,stage in stages.items() if i in ("101","102")]
    write(HERE/"evaluation.json",dict(cohorts=cohorts,terminal=dict(counts=add(z["counts"] for z in term_audit),
        mechanisms=mechanisms(e for z in term_audit for e in z["changes"]),fit={k:v for k,v in terminal.items() if k!="terminal_head"},gate_diagnostics=gate_diagnostics(choice)),
        stages=stages,cold_nets=cold,qualified=len(cold)==2 and min(cold)>=0 and sum(cold)>=4))
    print("cold paired",cold,flush=True)
if __name__=="__main__":main()
