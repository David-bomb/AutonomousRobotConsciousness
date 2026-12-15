"""Сколько команд успешного учителя требуется до передачи управления другому учителю."""
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
import torch
from frontier_data import FOLDER
from orientation37_sources import OUT as PROFILE,BANK as SOURCES
from orientation37_transfer import PARENT
from protocol import HERE,course,digest,read
from second_policy_decisions import OUT as BANK
from second_policy_student import OUT as STUDENT
from teacher_fork_probe import choose_many,drive
from train_policy_drift import network

OUT=HERE/"teacher-switch-span"
LIMIT=8


def main():
    torch.set_num_threads(1)
    closed=read(BANK/"data.json")
    profile=read(PROFILE/"result.json")
    k=profile["nominee"]
    alt=HERE/read(SOURCES/"registration.json")["actors"][k]["path"]
    weights={"old":alt/"weights.pt","new":PARENT/"weights.pt"}
    spec=dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),labels=digest(BANK/"data.json"),
              students=digest(STUDENT/"complete.json"),weights={k:digest(f) for k,f in weights.items()},cap=LIMIT,
              design="For every one of the 254 distinct certified second-generation decisions, restore its ACTUAL original "
              "prefix on the same train geometry, with unchanged stocks and memory. Switch from the losing teacher to "
              "the winning teacher for exactly k=0,1,...,8 commands, or to natural finish if sooner. Then let the losing "
              "teacher run to native termination. Check k=0 against the archived failing tape; force the full successful "
              "tape to reproduce the positive reference. Count the smallest tested useful k and how many genuine command "
              "differences it contains on the winning teacher's own prefix. Separate alternate33-wins from source37-wins. "
              "Consider training on multi-command prefixes only for at least 25 alternate-winning points across 15 parents "
              "and four families where one command fails but 2..8 suffice; always retain negative and nonmonotone results. "
              "No teacher lookup at dev, map-search labels or optimizer interaction.")
    course.register(OUT/"registration.json",spec)
    nets={tag:network(f) for tag,f in weights.items()}
    tasks=read(FOLDER/"train.json")["native"]
    bits={m["task"]:m for m in closed["shards"]}
    summaries=defaultdict(Counter)
    charts={}
    multi_parents=set()
    families=set()
    for i in range(0,len(tasks),20):
        part=f"{i:04d}.json"
        fs={"new":PROFILE/"train"/part,"old":SOURCES/k/"train"/part}
        assert digest(fs["new"])==profile["for37"]["train"][part] and digest(fs["old"])==profile["other_refs"]["train"][k][part]
        raw={tag:read(f) for tag,f in fs.items()}
        for j,row in enumerate(tasks[i:i+20]):
            if (HERE/"verified-target.json").exists(): return
            t=row["task_id"]
            f0=BANK/"shards"/(t+".json")
            assert digest(f0)==bits[t]["receipt"]
            meta=read(f0)
            tags=[v for v in meta["tags"] if v["kind"]=="decision"]
            if not tags: continue
            f=OUT/"cases"/(t+".json")
            if not f.exists():
                forkfile=BANK/"cases"/(t+".json")
                assert digest(forkfile)==meta["forks"]
                forks=read(forkfile)
                cache={tag:{} for tag in nets}
                cases=[]
                for tag in tags:
                    g=tag["winner"]
                    other="old" if g=="new" else "new"
                    src=tag["source"]
                    step=tag["step"]
                    a=raw[src][j]
                    b=next(v["record"] for v in forks[src] if v["step"]==step)
                    good,bad=(a,b) if a["success"] else (b,a)
                    assert good["success"] and not bad["success"] and good["commands"][:step]==bad["commands"][:step] and int(good["commands"][step])==tag["cmd"]
                    env=course.CourseRide(row)
                    for cmd in good["commands"][:step]: assert not env.step(int(cmd))[1]
                    trials=[]
                    mismatches=[]
                    ended=False
                    upto=min(LIMIT,len(good["commands"])-step)
                    for n in range(upto+1):
                        if n and ended: record=env.record()
                        else: record=drive(nets[other],deepcopy(env),cache[other])[1]
                        assert record["commands"][:step+n]==good["commands"][:step+n]
                        if n==0: assert record==bad
                        trials.append(record)
                        if n==upto: break
                        view=env.view()
                        choose_many(nets[other],[view],cache[other])
                        choose_many(nets[g],[view],cache[g])
                        move=int(good["commands"][step+n])
                        assert cache[g][view]==move
                        mismatches.append(cache[other][view]!=move)
                        ended=env.step(move)[1]
                        assert ended==(step+n+1==good["steps"])
                    for cmd in good["commands"][step+upto:]: env.step(int(cmd))
                    assert env.record()==good and mismatches[0]
                    for n in range(1,len(trials)):
                        if not mismatches[n-1]: assert trials[n]==trials[n-1]
                    first=next((n for n,ride in enumerate(trials) if ride["success"]),None)
                    cases.append(dict(source=src,winner=g,step=step,winning=good,first=first,different=mismatches,trials=trials))
                course.register(f,dict(parent=t,cases=cases))
            d=read(f)
            charts[t]=digest(f)
            for case in d["cases"]:
                g=case["winner"]
                first=case["first"]
                multi=first is not None and first>=2
                rs=case["trials"]
                for tag in (g,g+"/"+row["family"]):
                    c=summaries[tag]
                    c.update(points=1,one=first==1,multi=multi,unresolved=first is None,episodes=len(rs),
                             commands=sum(v["steps"] for v in rs),nonmonotone=any(a["success"] and not b["success"] for a,b in zip(rs,rs[1:])))
                    if first is not None: c["first-"+str(first)]+=1
                if g=="old" and multi: multi_parents.add(t); families.add(row["family"])
    assert summaries["old"]["points"]+summaries["new"]["points"]==closed["counts"]["decisions"]
    gate=summaries["old"]["multi"]>=25 and len(multi_parents)>=15 and len(families)>=4
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),summaries=summaries,files=charts,
                    multi_parents=sorted(multi_parents),multi_families=sorted(families),multi_eligible=gate))
    print("Physical length of a helpful teacher switch",dict(summaries["old"]),dict(summaries["new"]),len(multi_parents),gate,flush=True)


if __name__=="__main__": main()
