"""Independent replay of every transfer action and paired decomposition around the first two service types."""
from collections import Counter
from itertools import combinations
import json
import math
import sys
from seq_banks import HERE,rows,put
from contact_audit import Board
def replay(b,actions):
    st=b.origin();n={"F":0,"R":0};first=second=None;visits=[];status="RUNNING"
    for a in actions:
        assert status=="RUNNING";st,k,status=b.go(st,a)
        if k:
            n[k]+=1;p,f,h,t=st
            hit=dict(kind=k,step=t,position=b.pos(p),fuel=f,health=h,status=status)
            if second is None:
                visits.append(hit)
                if first is None:first=hit
                elif first["kind"]!=k:second=hit
    p,f,h,t=st;assert status!="RUNNING"
    return dict(steps=t,status=status,terminal=[*b.pos(p),f,h],first=first,second=second,initial_services=visits,refuels=n["F"],repairs=n["R"])
def stage(result):
    f,s=result["first"],result["second"]
    return (f["kind"] if f else "-")+"/"+(s["kind"] if s else result["status"])
def summary(a):return {k:a[k] for k in ("first","second","status","steps","terminal")}
def first_change(b,old,new):
    a=bytes.fromhex(old["actions"]);c=bytes.fromhex(new["actions"])
    if a==c:return None
    ix=next(i for i,(x,y) in enumerate(zip(a,c)) if x!=y)
    st=b.origin();seen=[]
    for m in a[:ix]:
        st,k,status=b.go(st,m);assert status=="RUNNING"
        if k and k not in seen:seen.append(k)
    p,f,h,t=st;return dict(step=t,position=b.pos(p),fuel=f,health=h,phase="pre" if not seen else seen[0] if len(seen)==1 else "both",
                             base=a[ix],candidate=c[ix])
def endpoints(old,new):
    def diff(a,b):
        if a is None or b is None:return "same absence" if a==b else "acquired" if b else "lost"
        if a["kind"]!=b["kind"]:return a["kind"]+" -> "+b["kind"]
        if a["position"]!=b["position"]:return "different address"
        if a["step"]!=b["step"]:return "earlier" if b["step"]<a["step"] else "later"
        return "same site and time"
    return [diff(old.get(k),new.get(k)) for k in ("first","second")]
def measured(splits):
    arms={};matched={};examples=[];rolls=[];total=0;n=0
    for split in splits:
        for r in rows(split):
            f=HERE/split/(r["name"]+".json");raw=json.loads(f.read_bytes());assert raw["geometry"]==r["geometry"]
            b=Board(r);n+=1;cases=raw["arms"];rolls.append(dict(name=r["name"],geometry=r["geometry"],tier=r["tier"],outcomes={k:summary(v) for k,v in cases.items()}))
            for k,v in cases.items():
                proof=replay(b,bytes.fromhex(v["actions"]));assert all(v[field]==value for field,value in proof.items())
                total+=v["steps"];obj=arms.setdefault(k,dict(outcomes=Counter(),service_path=Counter(),first=Counter(),second=Counter(),
                    first_steps=[],second_steps=[],interservice_steps=[],altered_actions=Counter(),public_phases=Counter(),success_by_tier=Counter(),steps=0,checked_after=0))
                obj["outcomes"][v["status"]]+=1;obj["service_path"][stage(v)]+=1;obj["steps"]+=v["steps"];obj["checked_after"]+=v["checked_after"]
                for h in v["changes"]:obj["altered_actions"][h[1]]+=1
                obj["public_phases"].update(v["phase_counts"]);obj["success_by_tier"][r["tier"]]+=v["status"]=="SUCCESS"
                for svc in ("first","second"):
                    hit=v[svc];obj[svc][hit["kind"] if hit else "-"]+=1
                    if hit:obj[svc+"_steps"].append(hit["step"])
                if v["second"]:obj["interservice_steps"].append(v["second"]["step"]-v["first"]["step"])
            for base in ("W9","contact","short","short-fixed","long-pre","long-post"):
                for target in (cases if base in ("W9","contact") else ("long",)):
                    if target==base:continue
                    a,c=cases[base],cases[target];am,bm=a["status"]=="SUCCESS",c["status"]=="SUCCESS"
                    tag="gain" if bm and not am else "loss" if am and not bm else "both_success" if am else "both_failure"
                    sig=base+" -> "+target
                    o=matched.setdefault(sig,dict(outcomes=Counter(),gain=[],loss=[],first_divergence={},first_contact={},opposite_contact={},identical_actions=0))
                    o["outcomes"][tag]+=1
                    if tag in ("gain","loss"):o[tag].append(r["name"])
                    divergence=first_change(b,a,c)
                    phase="identical" if divergence is None else divergence["phase"];o["first_divergence"].setdefault(phase,Counter())[tag]+=1
                    if divergence is None:o["identical_actions"]+=1
                    ftype,stype=endpoints(a,c)
                    o["first_contact"].setdefault(ftype,Counter())[tag]+=1;o["opposite_contact"].setdefault(stype,Counter())[tag]+=1
                    if target=="long" and divergence is not None and base in ("W9","contact","short","short-fixed"):
                        examples.append(dict(name=r["name"],geometry=r["geometry"],base=base,result=tag,divergence=divergence,
                                             first_difference=ftype,second_difference=stype,reference=summary(a),candidate=summary(c)))
    for o in matched.values():
        g,l=len(o["gain"]),len(o["loss"]);k=g+l
        o["exact_mcnemar"]=min(1.,2*sum(math.comb(k,i) for i in range(min(g,l)+1))/2**k)
    for o in arms.values():
        for k in ("first_steps","second_steps","interservice_steps"):
            v=o.pop(k);o["mean_"+k]=sum(v)/len(v) if v else None
    return dict(n=n,steps=total,arms=arms,paired=matched,cases=examples,episodes=rolls)
if __name__=="__main__":
    for key in sys.argv[1:] or ["hold-1","hold-2","both"]:
        result=measured(["hold-1","hold-2"] if key=="both" else [key]);put(HERE/(key+"-physical.json"),result)
        print(key,result["steps"],{k:v["outcomes"].get("SUCCESS",0) for k,v in result["arms"].items()},flush=True)
