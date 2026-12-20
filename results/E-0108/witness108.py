"""Trace selected training examples from the 214 prefixes to later banks, by locator and SHA."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from core108 import I,D,F,H,G,read,sha,digest,pinned,check,bind,name,pack
from impact108 import M

def main():
    imp=read(I/"impact.json")
    branches=imp["branches"]
    early=F/"native-archive-256"
    later=F/"service-cut-native-bank"
    student=F/"side-passage-student"
    decisions=F/"side-passage-native-decisions"
    remain=F/"remaining-native-rollouts"
    service=F/"service-achieved-goals"
    prep=F/"service-positive-preparation"
    A=read(early/"result.json")
    B=read(later/"result.json")
    old=read(F/"native-exposure/through-registered.json")
    check(not set(old["branches"])&branches.keys(),"Earlier dependency")
    for f,obj in ((early,A),(later,B)):check(obj["registration"]==digest(f/"registration.json"),"Registration")
    check(read(later/"registration.json")["sources"]["native-archive-256/result.json"]==digest(early/"result.json"),"Bank 680")
    check(read(service/"registration.json")["archived_native"]==digest(early/"result.json") and
        read(service/"registration.json")["online34"]==M["R34"]["sha256"],"Service data")
    check(read(prep/"data-registration.json")["source"]==digest(service/"inventory.json"),"Pairs")
    check(read(remain/"registration.json")["bank"]==digest(later/"result.json"),"Complement")
    check({k:M[t]["sha256"] for k,t in (("broad","H33"),("service","X32"),("ancestor","R34"))}==
        read(remain/"registration.json")["actors"],"Actors")
    orig=read(decisions/"registration.json")
    check(orig["archive"][later.name]==digest(later/"result.json") and orig["archive"][remain.name]==digest(remain/"result.json") and
        orig["actor"]==M["S37"]["sha256"] and read(student/"registration.json")["measurements"]==digest(decisions/"result.json"),"Side bank")
    data=read(student/"data.json")
    check(data["registration"]==digest(student/"registration.json"),"Student")
    labels={o["task"]:o for o in data["parents"]}
    cases=read(decisions/"result.json")["cases"]
    for t,p in labels.items():
        path=decisions/"cases"/(t+".json")
        check(digest(path)==cases[t],"Case SHA")
        c=read(path)
        check(c["parent"]==t and c["step"]==p["step"] and bool(c["counterfactual"]["success"])==p["helpful"]
            and bool(c["original"]["success"])!=p["helpful"],"Supervision")
    records=defaultdict(list)
    cuts={}
    selected={}
    for dest,obj in (("680",A),("703",B)):
        sub={}
        for k,r in obj["prefixes"].items():
            if k not in branches: continue
            prefix=r["prefix"] if dest=="680" else r
            z,=[v for v in branches[k]["budgets"].values() if v["prefix"]==prefix]
            sub[k]=dict(**z,first=branches[k]["first_accepted"])
        cuts[dest]=sub
        selected[dest]={}
        for t,cur in obj["best"].items():
            v=cur
            if dest=="703" and v["source"]=="original680":
                v=A["best"][t]
                check(v["record"]["commands"]==cur["record"]["commands"],"Changed witness")
            if v["source"]!="online":continue
            k,i,j=v["locator"]
            if k not in branches:continue
            check(1<=i<=sub[k]["groups"],"Outside prefix")
            prior=[x for x in branches[k]["items"] if x["accepted"] and x["group"]<i]
            desc=dict(branch=k,group=i,ride=j,donor=branches[k]["donor"],prior=len(prior),kind=branches[k]["kind"],
                    side_label=labels.get(t) if dest=="703" else None,carried=cur is not v,commands_hash=sha(cur["record"]["commands"].encode()))
            selected[dest][t]=desc
            records[k].append((i,j,t,cur["record"],desc))
    for k,items in records.items():
        with (F/"runs"/k/"groups.jsonl").open("rb") as file:
            body=[file.readline() for _ in range(max(x[0] for x in items))]
        for i,j,t,r,v in items:
            row=json.loads(body[i-1])
            z=row["rides"][j]
            check(row["task"]==t and row["group"]==i and z["success"] and z["steps"]==r["steps"] and
                z["commands"]==r["commands"] and z["name"]==r["name"] and z["actual_return"]==r["actual_return"],"Wrong locator")
            v["row"]=sha(body[i-1])
    service_sel={}
    service_counts=Counter()
    charges=read(service/"inventory.json")["cases"]["train"]
    pairs=read(prep/"data.json")["parents"]
    for t,ids in pairs.items():
        p=service/"train"/(t+".json")
        check(digest(p)==charges[t],"Train pair source")
        sample=read(p)
        for j,(pkeys,pair) in enumerate(zip(ids,sample["pairs"],strict=True)):
            for kind,tid in pkeys.items():
                target=pair[kind]
                check(tid==target["task"]["task_id"],"Service target")
                index=target["source_index"]
                service_counts["greedy" if index==0 else "sampled" if index<9 else "bank680"]+=1
                check(0<=index<=9,"Record index")
                if index==9:
                    check(A["best"][t]["record"]["commands"][:target["prefix_length"]]==target["record"]["commands"],"Service path")
                    service_sel[tid]=dict(band=kind,task=t,pair=j,witness=selected["680"].get(t))
    added=read(remain/"result.json")["new"]
    shortcuts={t:v for t,v in selected["703"].items() if t in labels}
    via_s={t:v for t,v in service_sel.items() if v["witness"]}
    def counter(tasks):
        sel=list(tasks.values())
        return dict(n=len(sel),branches=len({v["branch"] for v in sel}),prior=sum(v["prior"]>0 for v in sel),
                    by_donor=Counter(v["donor"] for v in sel),by_start=Counter(v["kind"] for v in sel))
    brief=dict(prefixes={k:len(s) for k,s in cuts.items()},
        prefixes_with_accepted={k:sum(z["first"]<=z["groups"] for z in s.values()) for k,s in cuts.items()},
        selected={k:counter(v) for k,v in selected.items()},targets=counter(shortcuts),
        side_bank=dict(total=len(labels),helpful=sum(v["helpful"] for v in labels.values()),in_703=len(labels.keys()&B["best"].keys()),
            from_extra=len(labels.keys()&added.keys()),extra_wins=Counter(v["actor"] for v in added.values())),
        from_214_helpful=sum(v["side_label"]["helpful"] for v in shortcuts.values()),service=service_counts,
        service_from_214=counter({tid:v["witness"] for tid,v in via_s.items()}))
    queue=defaultdict(lambda:defaultdict(list))
    for t,z in shortcuts.items():queue[z["branch"]]["side"].append(t)
    for t,z in via_s.items():queue[z["witness"]["branch"]]["service"].append(t)
    for t,z in selected["703"].items():queue[z["branch"]]["witnesses703"].append(t)
    for t,z in selected["680"].items():queue[z["branch"]]["witnesses680"].append(t)
    for key in cuts["703"]:queue[key]["cut"]=cuts["703"][key]
    print(brief,flush=True)
    bind(I/"witness.json",dict(script=digest(Path(__file__)),impact=digest(I/"impact.json"),counts=brief,cuts=cuts,selected=selected,
        decisions=shortcuts,service=service_sel,queue=queue,
        sources={name(p):digest(p) for home in (early,later,student,decisions,remain,service,prep)
            for p in (home/"registration.json",home/"result.json",home/"data.json",home/"inventory.json") if p.exists()},
        limit="Matched native demonstrations and side-decision parents. S38 labels follow counterfactual decisions, not the native witness action itself. Earlier accepted missing groups do not prove a specific causal gradient."))
if __name__=="__main__":main()
