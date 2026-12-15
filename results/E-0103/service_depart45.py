"""После реального обслуживания испытать все команды выхода с последующей политикой 45."""
from collections import Counter,defaultdict
from pathlib import Path
import torch

from service_family45 import SOURCE
from service_stuck_profile import degrees
from teacher_fork_probe import choose_many
from train_policy_drift import network
from retry_candidates import rides
from frontier_data import FOLDER
from protocol import HERE, SEED,course,read,digest
from policy_impl import MOVES

OUT=HERE/"depart45"

def points(row,rec):
    seen=set()
    env=course.CourseRide(row)
    sites=[]
    for j,c in enumerate(rec["commands"]):
        v=env.view()
        if v in seen:
            assert not rec["success"]
            break
        seen.add(v)
        if v.window[1][1] in "FR" and v.moved and degrees(v)>=2:sites.append(j)
        assert env.step(int(c))[1]==(j+1==len(rec["commands"]))
    else:assert env.record()==rec
    return list(dict.fromkeys([sites[0],sites[-1]])) if sites else []

def collect(net,cases):
    envs={}
    done={}
    views={}
    cache={}
    for tid,row,base,pos in cases:
        for a in range(8):
            sim=course.CourseRide(row)
            for cmd in base["commands"][:pos]:assert not sim.step(int(cmd))[1]
            v=sim.view()
            assert v.window[1][1] in "FR" and v.moved and degrees(v)>=2
            if (tid,pos) not in views:views[tid,pos]=v
            assert views[tid,pos]==v
            done[tid,pos,a]=sim.step(a)[1]
            envs[tid,pos,a]=sim
    choose_many(net,list(views.values()),cache)
    active=[k for k in envs if not done[k]]
    while active:
        vs=[envs[k].view() for k in active]
        choose_many(net,vs,cache)
        active=[k for k,v in zip(active,vs,strict=True) if not envs[k].step(cache[v])[1]]
    data=[]
    for tid,row,base,pos in cases:
        v=views[tid,pos]
        greedy=cache[v]
        tapes=[envs[tid,pos,a].record() for a in range(8)]
        assert tapes[greedy]==base
        dx,dy=v.last_move.value
        back=next(j for j,m in enumerate(MOVES) if m.value==(-dx,-dy))
        data.append(dict(task=tid,step=pos,greedy=greedy,back=back,site=v.window[1][1],rides=tapes))
    return data

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        collector=digest(HERE/"teacher_fork_probe.py"),baseline=digest(HERE/"retry_candidates.py"),
        design="All 960 original native training maps. First and last distinct actual arrival at F or R before the first repeated full view and with at least two possible moves. Replay prefix in real simulator, try all eight commands including collisions and continue with the same unchanged greedy 45. No inference-time changes, no labels from hidden variables or full maps."))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    net=network(actor)
    originals={}
    profile={}
    cases=[]
    total=Counter()
    for i in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        part=rows[i:i+20]
        tape=OUT/"native"/f"{i:04d}.json"
        if not tape.exists():course.register(tape,rides(net,part,0.,SEED))
        originals[tape.name]=digest(tape)
        for row,t in zip(part,read(tape),strict=True):
            assert row["name"]==t["name"]
            tid=row["task_id"]
            times=points(row,t)
            profile[tid]=times
            for j in times:cases.append((tid,row,t,j))
            total.update(n=1,success=t["success"],service=bool(t["services"]),eligible=bool(times),eligible_success=bool(times) and t["success"],
                         missed_after_service=bool(t["services"]) and not t["success"],commands=t["steps"])
        if i%200==0:print("greedy",i,dict(total),flush=True)
    course.register(OUT/"native/result.json",dict(files=originals,positions=profile,total=total,events=len(cases),registration=digest(OUT/"registration.json")))
    print("sites",len(cases),total,flush=True)
    stats=defaultdict(Counter)
    saved=defaultdict(set)
    hashes={}
    cost=Counter()
    for start in range(0,len(cases),12):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+12]
        if not path.exists():course.register(path,collect(net,part))
        records=read(path)
        hashes[path.name]=digest(path)
        for (tid,row,base,pos),rec in zip(part,records,strict=True):
            tapes=rec["rides"]
            assert rec["task"]==tid and len(tapes)==8 and rec["step"]==pos and tapes[rec["greedy"]]==base
            success=[j for j,t in enumerate(tapes) if t["success"]]
            tags=["all",rec["site"]]
            if pos==profile[tid][0]:tags.append("first")
            if pos==profile[tid][-1]:tags.append("last")
            for k in tags:
                stats[k].update(states=1,won=base["success"],any_win=bool(success),savable=bool(success) and not base["success"],
                    reversed=rec["back"]==rec["greedy"],only_reverse=success==[rec["back"]],any_reverse=rec["back"] in success)
                if success and not base["success"]:saved[k].add(tid)
            cost.update(episodes=8,commands=sum(r["steps"] for r in tapes),shared_prefix_commands=pos*8,wins=len(success))
        if start%180==0:print(start,dict(stats["all"]),dict(cost),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),native=digest(OUT/"native/result.json"),
        cost=cost,counts=stats,files=hashes,rescued={k:sorted(v) for k,v in saved.items()}))
    print(dict(stats),dict(cost),len(saved["all"]),flush=True)

if __name__=="__main__":main()
