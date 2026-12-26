"""Сопоставить один иной ход при первом входе в цикл и при первом повторе наблюдения."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import torch

from early_family39 import LEADER
from early39_expand import OUT as BANK
from early39_forks import OUT as PILOT
from frontier_data import FOLDER
from leader39_own_choices import OUT as GREEDY
from protocol import HERE, course, digest, read
from rollout_values import visit
from train_policy_drift import network

OUT=HERE/"loop39-rescue"


def find_cycle(row,ref):
    sim=course.CourseRide(row)
    trace=ref["commands"]
    times={}
    positions=[]
    first=None
    for t,a in enumerate(trace):
        v=sim.view()
        positions.append(v.position)
        if v in times:
            i=times[v]
            assert trace[i]==a
            if first is None:
                period=t-i
                assert not ref["success"]
                assert all(trace[j]==trace[i+(j-i)%period] for j in range(t,len(trace)))
                first=dict(enter=i,repeat=t,period=period,
                           kind="standing" if len(set(positions[i:t+1]))==1 else "moving")
        else:
            times[v]=t
        assert sim.step(int(a))[1]==(t+1==len(trace))
    assert sim.record()==ref
    return first


def probe(net,row,ref,cy):
    sim=course.CourseRide(row)
    turns={}
    live={}
    first=None
    for i,c in enumerate(ref["commands"]):
        if i==cy["enter"] or i==cy["repeat"]:
            if first is None:
                first=sim.view()
            assert first==sim.view()
            key="enter" if i==cy["enter"] else "repeat"
            turns[key]={}
            for a in range(8):
                if a==int(c):
                    continue
                fork=deepcopy(sim)
                turns[key][str(a)]=fork
                if not fork.step(a)[1]:
                    live[key,a]=fork
            if i==cy["repeat"]:
                break
        assert not sim.step(int(c))[1]
    cache={}
    visit(net,cache,[first])
    assert cache[first][0]==int(ref["commands"][cy["enter"]])
    while live:
        views=[s.view() for s in live.values()]
        visit(net,cache,views)
        live={k:s for (k,s),v in zip(live.items(),views,strict=True) if not s.step(cache[v][0])[1]}
    traces={k:{a:s.record() for a,s in arms.items()} for k,arms in turns.items()}
    for k,arms in traces.items():
        assert len(arms)==7
        for a,p in arms.items():
            assert p["commands"][:cy[k]+1]==ref["commands"][:cy[k]]+a
    return traces


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    panels=read(PILOT/"registration.json")["panels"]
    data=read(GREEDY/"result.json")["cases"]
    tasks={t["task_id"]:t for t in read(FOLDER/"train.json")["native"]}
    fixes={p["task"] for p in read(BANK/"data.json")["parents"] if p["helpful"]}
    assert len(tasks)==960 and set(tasks)==data.keys() and len(fixes)==231
    assert [len(panels[t]) for t in ("pilot","confirmation")]==[120,840]
    assert set(panels["pilot"]+panels["confirmation"])==set(tasks)
    spec=dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),source=digest(GREEDY/"result.json"),
        bank=digest(BANK/"data.json"),train=digest(FOLDER/"train.json"),panels=panels,forward=digest(HERE/"rollout_values.py"),
        design="Only unmodified training native greedy tapes. Identify first repeated full BlindView. Compare "
               "all seven other physical actions at first arrival vs first recurrence and immediately resume greedy. "
               "Audit all 960; probe beyond 120 if >=3 pilot rescues at either time. Consider expanding only if >=25 "
               "novel parents beyond 231 known corrections in >=4 families among 840 remaining. No dev use.")
    course.register(OUT/"registration.json",spec)
    net=network(LEADER/"weights.pt")
    files={}
    totals={}
    go=True
    for panel in ("pilot","confirmation"):
        n=Counter()
        new=Counter()
        for tid in panels[panel]:
            if (HERE/"verified-target.json").exists(): return
            row=tasks[tid]
            src=GREEDY/"cases"/(tid+".json")
            assert "train" in row["name"] and digest(src)==data[tid]
            ref=read(src)["base"]
            assert ref["name"]==row["name"]
            dest=OUT/"cases"/(tid+".json")
            if not dest.exists():
                cy=find_cycle(row,ref)
                trials=probe(net,row,ref,cy) if cy and go else {}
                course.register(dest,dict(task=tid,source=data[tid],cycle=cy,enabled=go,trials=trials))
            item=read(dest)
            assert item["source"]==data[tid] and item["task"]==tid and item["enabled"]==go
            files[tid]=digest(dest)
            n.update(maps=1,greedy=ref["success"],reference_steps=ref["steps"])
            cy=item["cycle"]
            if not cy: continue
            n[cy["kind"]]+=1
            n.update(cycles=1,redundant_commands=ref["steps"]-cy["repeat"],known=int(tid in fixes))
            if not go: continue
            yes={}
            n["prefix_steps"]+=cy["repeat"]
            for k,arms in item["trials"].items():
                yes[k]={a for a,s in arms.items() if s["success"]}
                n[k+"_wins"]+=len(yes[k])
                n[k+"_rescues"]+=int(bool(yes[k]))
                n[k+"_steps"]+=sum(s["steps"]-cy[k] for s in arms.values())
                n[k+"_trials"]+=len(arms)
            if yes["enter"] or yes["repeat"]:
                n["either"]+=1
                n[cy["kind"]+"_rescued"]+=1
                n["enter_only"]+=int(not yes["repeat"])
                n["repeat_only"]+=int(not yes["enter"])
                n["shared_command"]+=int(bool(yes["enter"]&yes["repeat"]))
                if tid not in fixes: new[row["family"]]+=1
        totals[panel]=dict(counts=n,novel=new,probed=go)
        course.register(OUT/(panel+".json"),totals[panel])
        print(panel,dict(n),dict(new),flush=True)
        if panel=="pilot": go=n["either"]>=3
    assert len(files)==960 and sum(v["counts"]["greedy"] for v in totals.values())==301
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),panels=totals,files=files,
                    eligible=go and sum(new.values())>=25 and len(new)>=4))


if __name__=="__main__":
    main()
