"""После неуспеха второго хода сравнить третье действие и второе отклонение на том же префиксе."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import torch

from early_family39 import LEADER
from early39_expand import OUT as BANK
from early39_forks import OUT as FORKS
from frontier_data import FOLDER
from leader39_own_choices import OUT as GREEDY
from protocol import HERE, course, digest, read
from rollout_values import visit
from train_policy_drift import network

OUT=HERE/"two39-choices"


def validate(row,tape):
    ride=course.CourseRide(row)
    given={}
    conflict=0
    for i,c in enumerate(tape["commands"]):
        v=ride.view()
        if given.setdefault(v,c)!=c:
            conflict+=1
        assert ride.step(int(c))[1]==(i+1==tape["steps"])
    assert ride.record()==tape
    return conflict


def sorted_actions(cache,view):
    best,logp=cache[view]
    order=sorted(range(8),key=lambda j:-logp[j])
    assert best==order[0]
    return order, logp[best]-logp[order[1]]


def paired(net,row,base,original):
    possible={}
    sim=course.CourseRide(row)
    history=set()
    cache={}
    ready={}
    live={}
    trace_steps=0
    for t,c in enumerate(base["commands"]):
        if t>max(original["close"]): break
        v=sim.view()
        assert v not in history
        history.add(v)
        if t in original["close"]:
            trial=original["trials"][str(t)]
            old=trial["record"]
            assert old["commands"][:t]==base["commands"][:t] and int(old["commands"][t])==trial["action"]
            if not old["success"]:
                branch=deepcopy(sim)
                seen=set(history)
                seq=[]
                for j,a in enumerate(old["commands"][t:],t):
                    if j>t:
                        u=branch.view()
                        if u in seen: break
                        seq.append((j,u,int(a)))
                        seen.add(u)
                    assert branch.step(int(a))[1]==(j+1==old["steps"])
                    trace_steps+=1
                if seq:
                    possible[t]=(deepcopy(sim),v,seq,trial)
        assert sim.step(int(c))[1]==(t+1==base["steps"])
        trace_steps+=1
    visit(net,cache,[u for _,v,seq,_ in possible.values() for u in [v]+[s[1] for s in seq]])
    for t,(prefix,v,seq,trial) in possible.items():
        rank,_=sorted_actions(cache,v)
        assert rank[0]==int(base["commands"][t]) and rank[1]==trial["action"]
        candidates=[]
        for j,u,a in seq:
            actions,gap=sorted_actions(cache,u)
            assert actions[0]==a
            candidates.append((gap,j,actions[1]))
        _,j,next_a=min(candidates)
        for arm in ("third","twice"):
            branch=deepcopy(prefix)
            if arm=="third":
                chosen=rank[2]
                when=t
            else:
                for a in trial["record"]["commands"][t:j]:
                    assert not branch.step(int(a))[1]
                when=j
                chosen=next_a
            done=branch.step(chosen)[1]
            ready[t,arm]=(branch,when,chosen)
            if not done: live[t,arm]=branch
    while live:
        views=[env.view() for env in live.values()]
        visit(net,cache,views)
        live={k:env for (k,env),v in zip(live.items(),views,strict=True) if not env.step(cache[v][0])[1]}
    results=[]
    for (t,arm),(branch,when,chosen) in ready.items():
        tape=branch.record()
        ref=base if arm=="third" else original["trials"][str(t)]["record"]
        assert tape["commands"][:when+1]==ref["commands"][:when]+str(chosen)
        assert tape["commands"][:t]==base["commands"][:t]
        conflict=validate(row,tape) if tape["success"] else None
        results.append(dict(arm=arm,start=t,changed=when,action=chosen,record=tape,conflict=conflict))
    return dict(task=row["task_id"],trials=results,prefix_steps=trace_steps)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    panels=read(FORKS/"registration.json")["panels"]
    frames=read(FORKS/"result.json")["cases"]
    files=read(GREEDY/"result.json")["cases"]
    fixed={p["task"] for p in read(BANK/"data.json")["parents"] if p["helpful"]}
    tasks={v["task_id"]:v for v in read(FOLDER/"train.json")["native"]}
    assert len(tasks)==960 and tasks.keys()==files.keys()==frames.keys() and len(fixed)==231
    assert set(panels["pilot"]+panels["confirmation"])==tasks.keys()
    spec=dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),source=digest(GREEDY/"result.json"),
        bank=digest(BANK/"data.json"),train=digest(FOLDER/"train.json"),panels=panels,forward=digest(HERE/"rollout_values.py"),
        forks=digest(FORKS/"result.json"),design="428 training greedy failures outside the earlier bank. At each "
        "of up to eight low-gap eligible steps with failed runner-up and at least one following fresh view, "
        "compare third ranked now against runner-up twice (next at tightest gap on already observed new "
        "continuation before first repeated view). Physical prefix, unchanged greedy continuation, verified "
        "success return, reject label conflicts. Continue if one arm gets 5 pilot novel parents. Consider "
        "preparation at 25 novel conflict-free parents in >=4 families per arm in confirmation. No dev.")
    course.register(OUT/"registration.json",spec)
    net=network(LEADER/"weights.pt")
    stored={}
    totals={}
    arms=("third","twice")
    for panel in ("pilot","confirmation"):
        n=Counter()
        new={arm:Counter() for arm in arms}
        for tid in panels[panel]:
            if (HERE/"verified-target.json").exists(): return
            src=GREEDY/"cases"/(tid+".json")
            assert "train" in tasks[tid]["name"] and digest(src)==files[tid]
            base=read(src)["base"]
            if base["success"] or tid in fixed:
                assert not (base["success"] and tid in fixed)
                continue
            fork=FORKS/"cases"/(tid+".json")
            assert digest(fork)==frames[tid]
            dest=OUT/"cases"/(tid+".json")
            if not dest.exists():
                course.register(dest,paired(net,tasks[tid],base,read(fork)))
            item=read(dest)
            assert item["task"]==tid
            stored[tid]=digest(dest)
            n.update(maps=1,prefix_steps=item["prefix_steps"])
            wins={}
            for arm in arms:
                runs=[q for q in item["trials"] if q["arm"]==arm]
                wins[arm]=False
                for q in runs:
                    rec=q["record"]
                    n[arm+"_attempts"]+=1
                    n[arm+"_steps"]+=rec["steps"]-q["start"]
                    n[arm+"_wins"]+=rec["success"]
                    if rec["success"]:
                        n["validation_steps"]+=rec["steps"]
                        if not q["conflict"]: wins[arm]=True
                        else: n[arm+"_conflicts"]+=1
                if wins[arm]: new[arm][tasks[tid]["family"]]+=1
            if all(wins.values()): n["both"]+=1
        assert n["third_attempts"]==n["twice_attempts"]
        totals[panel]=dict(counts=n,novel=new)
        course.register(OUT/(panel+".json"),totals[panel])
        print(panel,n,new,flush=True)
        if panel=="pilot" and max(sum(c.values()) for c in new.values())<5: break
    if "confirmation" in totals: assert len(stored)==428
    eligible=[arm for arm,c in new.items() if "confirmation" in totals and sum(c.values())>=25 and len(c)>=4]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),panels=totals,files=stored,eligible=eligible))


if __name__=="__main__":
    main()
