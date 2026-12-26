"""One forced native action and a full unchanged W9 continuation on original training geometries."""
from collections import Counter,defaultdict,deque
import hashlib
import json
from common import HERE,read,write,restore,env,step,Status,q9,legal,sha
from controller import Controller,physical_targets
from audit import Ledger
import numpy as np

def choose_cases():
    ctrl=Controller();options=defaultdict(list);masks=Counter()
    for name,g,split,_,_ in read(HERE/"examples.json")["records"]:
        if split!="train":continue
        record=read(HERE/"observations"/(name+".json"))
        for i,snap,old,_ in record["samples"]:
            v=restore(snap);targets=physical_targets(v)
            if not targets:continue
            s,t=targets[0];old=tuple(old);pred=ctrl.forecast(v,old,("connected","disconnected"));allowed=legal(v)
            qs=q9(v,old);base=int(np.argmax(qs));assert base==int(record["actions"][i])
            picks={}
            for family,(p,_) in pred.items():
                utility=p[t,:,2]-(.05 if s==0 else .30)*p[t,:,0]
                picks[family]=max(allowed,key=lambda a:(utility[a],float(qs[a]),-a))
            diff=picks["connected"]!=picks["disconnected"]
            if not diff and picks["connected"]==base:continue
            group=("FR"[t],int(diff),int(s>2));key=hashlib.sha256(f"gauge-terminal|{g}|{i}".encode()).hexdigest()
            masks[str(group)]+=1
            options[group].append((key,dict(name=name,geometry=g,at=i,target=t,slack=s,group=list(group),
                 actions=dict(wave9=base,**picks),prefix=record["actions"][:i],source_stock=[v.fuel,v.health],
                 gauge=[v.fuel_distance,v.repair_distance],previous=list(old))))
    queues={k:deque(sorted(v,key=lambda x:x[0])) for k,v in options.items()};seen=set();selected=[]
    while len(selected)<96 and any(queues.values()):
        for kind in sorted(queues):
            while queues[kind] and queues[kind][0][1]["geometry"] in seen:queues[kind].popleft()
            if not queues[kind]:continue
            key,case=queues[kind].popleft();seen.add(case["geometry"]);selected.append(case)
            if len(selected)==96:break
    doc=dict(selection=selected,candidate_bins=masks,plan=sha(HERE/"terminal-plan.md"),freeze=sha(HERE/"freeze.json"))
    p=HERE/"terminal-selection.json"
    if p.exists():assert read(p)==doc
    else:write(p,doc)
    return selected

def execute(case,row):
    e=env(row);ledger=Ledger(row);branches={}
    for a in sorted(set(case["actions"].values())):
        e.reset();old=(None,None)
        for c in case["prefix"]:old=step(e,int(c))
        v=e.view;assert list(old)==case["previous"] and [v.fuel_distance,v.repair_distance]==case["gauge"]
        assert [e.fuel,e.health]==case["source_stock"];old=step(e,a)
        nextg=[e.view.fuel_distance,e.view.repair_distance];actions=list(case["prefix"]+str(a))
        while e.status is Status.RUNNING:
            b=int(np.argmax(q9(e.view,old)));actions.append(str(b));old=step(e,b)
        seq="".join(actions);replay,states=ledger.replay(seq,[case["at"]]);assert replay["outcome"]==e.status.name
        assert replay["end"]==[list(e.position),e.fuel,e.health] and nextg==states[case["at"]]["next"]
        branches[str(a)]=dict(actions=seq,after=nextg,**replay)
    return dict(case=case,branches=branches)

def main():
    selections=choose_cases();outcomes=defaultdict(Counter);paired=defaultdict(Counter);examples=defaultdict(list);total=Counter()
    for i,case in enumerate(selections):
        p=HERE/"terminal"/(case["name"]+".json")
        if not p.exists():write(p,execute(case,read(HERE/"observations"/(case["name"]+".json"))["row"]))
        z=read(p);assert z["case"]==case;k=case["target"];acts=case["actions"]
        total["states"]+=1;total["distinct_complete_routes"]+=len(z["branches"])
        total["physical_actions_from_A"]+=sum(t["steps"] for t in z["branches"].values())
        for family,a in acts.items():
            tr=z["branches"][str(a)];outcomes[family][tr["outcome"]]+=1
            outcomes[family]["improved_gauge"]+=tr["after"][k]<case["gauge"][k]
        for right in ("wave9","disconnected"):
            for stratum in ("all","different"):
                if stratum=="different" and acts["connected"]==acts[right]:continue
                t=paired[right+"/"+stratum];t["states"]+=1
                l,r=(z["branches"][str(acts[f])] for f in ("connected",right))
                if (l["outcome"]=="SUCCESS")!=(r["outcome"]=="SUCCESS"):
                    which="gains" if l["outcome"]=="SUCCESS" else "losses";t[which]+=1;examples[right+"/"+stratum+"/"+which].append(case["name"])
                hit1=l["after"][k]<case["gauge"][k];hit2=r["after"][k]<case["gauge"][k]
                t["direction_gains"]+=bool(hit1 and not hit2);t["direction_losses"]+=bool(hit2 and not hit1)
        if (i+1)%15==0:print("one-step branches",i+1,flush=True)
    write(HERE/"terminal-summary.json",dict(counts=total,outcomes=outcomes,pairs=paired,changed=examples,selection=sha(HERE/"terminal-selection.json")))
    print("terminal",total,dict(paired),flush=True)
if __name__=="__main__":main()
