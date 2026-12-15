"""Восемь физических первых действий на 960 учебных картах. Дальше действует лидер 44."""
from collections import Counter,defaultdict
from pathlib import Path
import torch

from service_cycle44 import LEADER,RUNS
from service_stuck_profile import degrees
from teacher_fork_probe import choose_many
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import MOVES

OUT=HERE/"start44"

def collect(net,part,original):
    envs={}
    done={}
    views={}
    cache={}
    moved={}
    for row in part:
        tid=row["task_id"]
        views[tid]=course.CourseRide(row).view()
        for a in range(8):
            sim=course.CourseRide(row)
            assert sim.view()==views[tid]
            done[tid,a]=sim.step(a)[1]
            envs[tid,a]=sim
            moved[tid,a]=bool(sim.view().moved)
    choose_many(net,list(views.values()),cache)
    active=[k for k in envs if not done[k]]
    while active:
        vs=[envs[k].view() for k in active]
        choose_many(net,vs,cache)
        active=[k for k,v in zip(active,vs,strict=True) if not envs[k].step(cache[v])[1]]
    data={}
    for row in part:
        tid=row["task_id"]
        v=views[tid]
        greedy=cache[v]
        tapes=[envs[tid,a].record() for a in range(8)]
        assert tapes[greedy]==original[row["name"]]
        moves=[moved[tid,a] for a in range(8)]
        assert sum(moves)==degrees(v)>=1
        data[tid]=dict(greedy=greedy,moved=moves,rides=tapes)
    return data

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=LEADER/"weights.pt"
    base=read(RUNS/"leader/result.json")
    assert read(RUNS/"leader/registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"leader/result.json"),collector=digest(HERE/"teacher_fork_probe.py"),
        design="After observing train failures before a service, check first-action sensitivity even in a two-way corridor or dead end. At every training start, try all physical actions. Continue with single unchanged frozen greedy 44. Verify original outcome for greedy action. No labels from full maps, no inference intervention."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"leader"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    net=network(actor)
    counts=defaultdict(Counter)
    hashes={}
    for start in range(0,len(rows),16):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=rows[start:start+16]
        if not path.exists():course.register(path,collect(net,part,original))
        records=read(path)
        hashes[path.name]=digest(path)
        for row in part:
            rec=records[row["task_id"]]
            rides=rec["rides"]
            g=rec["greedy"]
            base=original[row["name"]]
            assert rides[g]==base and len(rides)==8
            success=[j for j,t in enumerate(rides) if t["success"]]
            good_move=[j for j in success if rec["moved"][j]]
            dx,dy=MOVES[g].value
            opposite=any(MOVES[j].value==(-dx,-dy) for j in good_move)
            for k in ("all",str(sum(rec["moved"])),row["family"]):
                counts[k].update(states=1,won=base["success"],any_win=bool(success),savable=bool(success) and not base["success"],
                    saved_move=bool(good_move) and not base["success"],opposite_save=opposite and not base["success"],
                    multi_win=len(success)>1,all_win=len(success)==8,episodes=8,commands=sum(r["steps"] for r in rides),wins=len(success))
        if start%160==0:print(start,dict(counts["all"]),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes))
    print({k:dict(counts[k]) for k in ("all","1","2")},flush=True)

if __name__=="__main__":main()
