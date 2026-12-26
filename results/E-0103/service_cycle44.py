"""В каких точках повторяющегося пути одна замена физической команды ещё меняет исход?"""
from collections import Counter,defaultdict
from pathlib import Path
import torch

from service_leader44_train import OUT as RUNS,SOURCES
from teacher_fork_probe import choose_many
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from service_stuck_profile import degrees

OUT=HERE/"cycle44"
LEADER=SOURCES["leader"]


def positions(row,rec):
    seen={}
    visited=set()
    forks=[]
    repeats=[]
    env=course.CourseRide(row)
    for i,c in enumerate(rec["commands"]):
        v=env.view()
        if v in seen:
            first=seen[v]
            assert not rec["success"]
            key={}
            before=[j for j in forks if j<first]
            during=[j for j in forks if j>=first]
            if before:key[before[-1]]=["before"]
            if during:
                key[during[0]]=["enter"]
                key.setdefault(during[-1],[]).append("last")
            return dict(kind="stationary" if first+1==i else "moving",entry=first,period=i-first,positions=key)
        if degrees(v)>=3:
            forks.append(i)
            if v.position in visited:repeats.append(i)
        seen[v]=i
        visited.add(v.position)
        assert env.step(int(c))[1]==(i+1==len(rec["commands"]))
    assert env.record()==rec
    if rec["success"]:
        key={(repeats or forks)[-1]:["won-repeat" if repeats else "won-last"]} if forks else {}
        return dict(kind="won",positions=key)
    return dict(kind="other",positions={})


def collect(net,cases):
    envs={}
    ends={}
    cache={}
    views={}
    revealed={}
    for tid,row,base,pos in cases:
        for a in range(8):
            sim=course.CourseRide(row)
            for cmd in base["commands"][:pos]:
                assert not sim.step(int(cmd))[1]
            v=sim.view()
            if (tid,pos) not in views:views[tid,pos]=v
            assert views[tid,pos]==v
            ends[tid,pos,a]=sim.step(a)[1]
            envs[tid,pos,a]=sim
            after=sim.view()
            diff=sum(r.count("?") for r in v.memory)-sum(r.count("?") for r in after.memory)
            assert diff>=0
            revealed[tid,pos,a]=dict(new=diff,moved=bool(after.moved))
    choose_many(net,list(views.values()),cache)
    active=[k for k in envs if not ends[k]]
    while active:
        vs=[envs[k].view() for k in active]
        choose_many(net,vs,cache)
        active=[k for k,v in zip(active,vs,strict=True) if not envs[k].step(cache[v])[1]]
    data=[]
    for tid,row,base,pos in cases:
        v=views[tid,pos]
        greedy=int(base["commands"][pos])
        assert cache[v]==greedy
        tapes=[envs[tid,pos,a].record() for a in range(8)]
        assert tapes[greedy]==base
        obs=[revealed[tid,pos,a] for a in range(8)]
        assert sum(o["moved"] for o in obs)==degrees(v)>=3
        data.append(dict(task=tid,greedy=greedy,step=pos,effects=obs,rides=tapes))
    return data


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=LEADER/"weights.pt"
    base=read(RUNS/"leader/result.json")
    assert read(RUNS/"leader/registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"leader/result.json"),collector=digest(HERE/"teacher_fork_probe.py"),
        design="After normal greedy train rides, select the last observed degree>=3 fork before a cycle and the first and last such forks within the first full period. For successful greedy rides take the last revisited fork, otherwise the final fork. From each actual prefix try all eight commands followed by the same frozen greedy 44. Verify original outcome. No use of private resources or planning. Measure new visible cells only after real physical steps. No modifications to any evaluation."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"leader"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    cases=[]
    profile={}
    for row in read(FOLDER/"train.json")["native"]:
        tid=row["task_id"]
        assert "train" in row["name"]
        rec=original[row["name"]]
        z=positions(row,rec)
        profile[tid]=z
        for step in z["positions"]:cases.append((tid,row,rec,step))
    assert len(profile)==960
    course.register(OUT/"locations.json",dict(profiles=profile,counts=Counter(q["kind"] for q in profile.values()),events=len(cases)))
    net=network(actor)
    total=Counter()
    counts=defaultdict(Counter)
    saved=defaultdict(set)
    hashes={}
    for start in range(0,len(cases),8):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+8]
        if not path.exists():course.register(path,collect(net,part))
        records=read(path)
        hashes[path.name]=digest(path)
        for (tid,row,base,pos),rec in zip(part,records,strict=True):
            rides=rec["rides"]
            assert rec["task"]==tid and len(rides)==8 and rec["step"]==pos and rides[rec["greedy"]]==base
            success=[j for j,t in enumerate(rides) if t["success"]]
            opens=[j for j in success if rec["effects"][j]["new"]>0]
            viable=int(bool(success))
            tags=profile[tid]["positions"][pos]
            for k in [profile[tid]["kind"],*tags]:
                counts[k].update(states=1,any_win=viable,any_loss=int(len(success)<8),
                    any_open_win=bool(opens),only_open_win=bool(opens) and len(opens)==len(success),
                    greedy_open=rec["effects"][rec["greedy"]]["new"]>0)
                if viable and not base["success"]:saved[k].add(tid)
            total.update(states=1,episodes=8,commands=sum(r["steps"] for r in rides),shared_prefix_commands=pos*8,
                baseline=base["success"],accessible=viable,wins=len(success))
        if start%80==0:print(start,dict(total),flush=True)
    total["rescued_maps"]=len(saved["moving"]|saved["stationary"])
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),locations=digest(OUT/"locations.json"),
        total=total,counts=counts,files=hashes,rescued={k:sorted(v) for k,v in saved.items()}))
    print(dict(total),dict(counts),flush=True)


if __name__=="__main__":main()
