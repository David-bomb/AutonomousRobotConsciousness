"""Восемь проверок одной фактической развилки на каждой учебной карте. Оценивание отделено."""
from collections import Counter
from pathlib import Path
import torch

from service_window_profile import observe,ACTORS,SOURCES,OUT as OBS
from teacher_fork_probe import choose_many
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import MOVES

OUT=HERE/"window-trials"


def collect(net,cases):
    envs={}
    ends={}
    cache={}
    views={}
    for row,pos,base in cases:
        tid=row["task_id"]
        for a in range(8):
            sim=course.CourseRide(row)
            for cmd in base["commands"][:pos]:
                assert not sim.step(int(cmd))[1]
            v=sim.view()
            if tid not in views:views[tid]=v
            assert views[tid]==v
            ends[tid,a]=sim.step(a)[1]
            envs[tid,a]=sim
    choose_many(net,list(views.values()),cache)
    active=[k for k in envs if not ends[k]]
    while active:
        vs=[envs[k].view() for k in active]
        choose_many(net,vs,cache)
        active=[k for k,v in zip(active,vs,strict=True) if not envs[k].step(cache[v])[1]]
    data={}
    for row,pos,base in cases:
        tid=row["task_id"]
        v=views[tid]
        greedy=int(base["commands"][pos])
        assert cache[v]==greedy
        tapes=[envs[tid,a].record() for a in range(8)]
        assert tapes[greedy]==base
        under=[observe(v,a) for a in range(8)]
        assert all(m["choice"] and not m["center"] for m in under)
        status=["service" if x["accept"] else "wall" if x["hit"] else "other" for x in under]
        assert "service" in status and "other" in status
        data[tid]=dict(family=row["family"],greedy=greedy,step=pos,actions=status,rides=tapes)
    return data


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCES["long"]/"weights.pt"
    base=read(ACTORS/"long/result.json")
    assert read(ACTORS/"long/registration.json")["actor"]==digest(actor)
    source=read(OBS/"long/result.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        observer=digest(OBS/"long/result.json"),baseline=digest(ACTORS/"long/result.json"),collector=digest(HERE/"teacher_fork_probe.py"),
        design="All eight first-choice actions, then the original frozen greedy 43 through physical termination, only on original training starts. The candidate position depends solely on the public window and the already taken prefix. Confirm original greedy record exactly. Count commands including duplicated prefixes separately."))
    original={}
    for file,h in base["files"].items():
        f=ACTORS/"long"/file
        assert h==digest(f)
        for t in read(f):original[t["name"]]=t
    cases=[]
    for row in read(FOLDER/"train.json")["native"]:
        tid=row["task_id"]
        assert "train" in row["name"]
        indices=[int(i) for i,x in source["details"][tid].items() if x["choice"] and not x["center"]]
        if indices:cases.append((row,min(indices),original[row["name"]]))
    assert len(cases)==739
    net=network(actor)
    total=Counter()
    counts=Counter()
    hashes={}
    for start in range(0,len(cases),8):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+8]
        if not path.exists():course.register(path,collect(net,part))
        records=read(path)
        hashes[path.name]=digest(path)
        assert len(records)==len(part)
        for row,pos,base in part:
            rec=records[row["task_id"]]
            rides=rec["rides"]
            assert len(rides)==8 and rec["step"]==pos and rides[rec["greedy"]]==base
            kinds=rec["actions"]
            current=kinds[rec["greedy"]]
            win=base["success"]
            key=current+"-"+str(win)
            counts[key]+=1
            switches={"service","other","wall"}
            for k in sorted(switches):
                options=[z for t,z in zip(kinds,rides,strict=True) if t==k]
                if not options:continue
                if any(x["success"] for x in options):counts[key+"-to-"+k+"-win"]+=1
                if not all(x["success"] for x in options):counts[key+"-to-"+k+"-loss"]+=1
            total.update(maps=1,episodes=8,commands=sum(r["steps"] for r in rides),shared_prefix_commands=pos*8,
                baseline=win,accessible=int(any(r["success"] for r in rides)),
                new=int(not win and any(r["success"] for r in rides)),wins=sum(r["success"] for r in rides))
        if start%80==0:print(start,dict(total),flush=True)
    assert total["baseline"]==351 and total["episodes"]==739*8
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),total=total,counts=counts,files=hashes))
    print(dict(total),dict(counts),flush=True)


if __name__=="__main__":main()
