"""Сравнить самостоятельное исследование от A и от B на исходных трудных учебных картах."""
from collections import Counter,defaultdict
from pathlib import Path
import random
import torch
from frontier_data import FOLDER
from maze.grid import wave
from orientation37_transfer import PARENT
from orientation_exploration import collect
from protocol import HERE,SEED,course,digest,read
from remaining_finish_approach import OUT as BANK
from remaining_distance_profile import OUT as LEVELS
from reverse_own_traces import OPPOSITE,reversed_row
from retry_candidates import rides
from train_policy_drift import network

OUT=HERE/"reverse-unreached-exploration"


def backtrack(row,reverse,tape,dist):
    env=course.CourseRide(reverse)
    inverse=[]
    outward=0
    for j,c in enumerate(tape["commands"]):
        before=env.env.position
        assert env.step(int(c))[1]==(j+1==tape["steps"])
        after=env.env.position
        outward=max(outward,dist[after])
        if before!=after: inverse.append((after,before,OPPOSITE[int(c)]))
    assert env.record()==tape
    if not tape["success"]: return outward,None
    actor=course.CourseRide(row)
    for after,before,cmd in reversed(inverse):
        assert actor.env.position==after
        _,end=actor.step(cmd)
        assert actor.env.position==before
        if end: break
    verified=actor.record()
    assert verified["status"]!="RUNNING" and verified["bumps"]==0 and verified["name"]==row["name"]
    return outward,verified


def main():
    torch.set_num_threads(1)
    old=read(BANK/"result.json")
    task={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    hard=sorted(t for t,x in old["parents"].items() if not x["solved"])
    by=defaultdict(list)
    for t in hard: by[task[t]["family"]].append(t)
    pilot=sorted(t for f,ts in by.items() for t in random.Random("E103-native-inverse/"+f).sample(ts,min(6,len(ts))))
    spec=dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),population=digest(BANK/"result.json"),
              distance=digest(LEVELS/"result.json"),actor=digest(PARENT/"weights.pt"),pilot=pilot,
              design="On the 235 original training parents still without a real successful tape, compare the same frozen dev37 "
              "from original A with its own trips from original B after swapping only the two markers, preserving stations and "
              "initial stocks. One greedy and 32 actual T=.25 attempts per direction with matched uniform streams, first 16 "
              "form the lower stochastic budget. Re-drive each B-to-A success backwards: only invert its actual moved edges "
              "and start afresh at ORIGINAL A under unchanged native physics. Retain all rejections; count a new original "
              "success only for an actual terminal return on original B. On each reversed tape also measure the largest "
              "geometric distance travelled from original B for a possible nested start curriculum. Pilot across available "
              "families then expand if >=3 native geometries have an observed finish in either direction, or if >=10 parents "
              "across >=3 families reach outward distance 24 on at least one reverse ride. The geometry calculation is a map "
              "diagnostic. No computed route, inference-time search, stock input or reuse on development.")
    course.register(OUT/"registration.json",spec)
    net=network(PARENT/"weights.pt")
    summary=defaultdict(Counter)
    cases={}
    actual={}
    beyond=set()
    lineage={}
    for phase,ids in (("pilot",pilot),("remaining",sorted(set(hard)-set(pilot)))):
        if phase=="remaining" and not read(OUT/"pilot.json")["expand"]: break
        for tid in ids:
            if (HERE/"verified-target.json").exists(): return
            row=task[tid]
            f=OUT/"cases"/(tid+".json")
            if not f.exists():
                back=reversed_row(row)
                goal=course.locate(row["grid"],"B")
                dist={p:d for p,d,_ in wave(row["grid"],[goal])}
                seeds=[f"E103-unreached-bidirectional/{tid}/{n}" for n in range(32)]
                data={}
                for k,env in (("forward",row),("back",back)):
                    rs=[*rides(net,[env],0.,SEED),*collect(net,env,seeds)]
                    assert len(rs)==33 and all(v["name"]==env["name"] and v["shortest"]==env["feasible_length"] for v in rs)
                    data[k]=rs
                cache={}
                validated=[]
                for ride in data["back"]:
                    c=ride["commands"]
                    if c not in cache: cache[c]=backtrack(row,back,ride,dist)
                    far,record=cache[c]
                    validated.append(dict(outward=far,native=record))
                course.register(f,dict(parent=tid,forward=data["forward"],back=data["back"],inverse=validated,
                                reverse_feasible=back["feasible_length"] is not None))
            c=read(f)
            cases[tid]=digest(f)
            cands=[]
            if max(v["outward"] for v in c["inverse"])>=24: beyond.add(tid)
            for n in (16,32):
                fc=c["forward"][:n+1]
                bc=c["back"][:n+1]
                inv=c["inverse"][:n+1]
                forward=[(v["steps"],v["commands"],"forward",i,v) for i,v in enumerate(fc) if v["success"]]
                reverse=[(v["native"]["steps"],v["native"]["commands"],"inverse",i,v["native"]) for i,v in enumerate(inv)
                         if v["native"] is not None and v["native"]["success"]]
                st=summary[str(n)]
                st.update(parents=1,forward=int(bool(forward)),reverse_won=int(any(v["success"] for v in bc)),certified_inverse=int(bool(reverse)),
                          union=int(bool(forward or reverse)),only_forward=bool(forward and not reverse),only_inverse=bool(reverse and not forward),
                          both=bool(reverse and forward),reverse_feasible=c["reverse_feasible"],physical_forward=sum(v["steps"] for v in fc),
                          physical_back=sum(v["steps"] for v in bc),inverse_commands=sum(v["native"]["steps"] for v in inv if v["native"]),
                          reverse_successes=sum(v["success"] for v in bc),certified_successes=len(reverse))
                if n==32: cands=forward+reverse
            if cands:
                _,_,kind,j,record=min(cands,key=lambda x:x[:4])
                actual[tid]=record
                lineage[tid]=dict(kind=kind,trial=j)
        if phase=="pilot":
            fs={task[t]["family"] for t in beyond}
            gate=len(actual)>=3 or (len(beyond)>=10 and len(fs)>=3)
            course.register(OUT/"pilot.json",dict(maps=len(ids),native=len(actual),outward24=len(beyond),outward_families=sorted(fs),expand=gate))
            print("Reverse-start pilot",len(ids),len(actual),len(beyond),gate,flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),cases=cases,summary=summary,
                    actual=actual,lineage=lineage,outward24=sorted(beyond)))
    print("New source37, true native successes by direction",dict(summary["32"]),"new native",len(actual),"outward24",len(beyond),flush=True)


if __name__=="__main__": main()
