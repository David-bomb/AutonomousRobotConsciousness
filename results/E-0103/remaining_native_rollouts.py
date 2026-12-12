"""Сравнить 16 и 32 собственные попытки трёх GRPO на исходных учебных картах без известного финиша."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch
from frontier_data import FOLDER
from orientation_exploration import collect
from policy_impl import Navigator
from protocol import HERE,course,digest,read
from service_cut_native_bank import OUT as BANK
from service_source_transfer import OUT as SOURCES

OUT=HERE/"remaining-native-rollouts"
DONORS=("ancestor","broad","service")


def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    old=read(BANK/"result.json")
    remaining=old["missing"]
    assert len(remaining)==257 and set(remaining)==tasks.keys()-old["best"].keys()
    train=read(SOURCES/"registration.json")
    by=defaultdict(list)
    for tid in remaining: by[tasks[tid]["family"]].append(tid)
    pilot=sorted(t for f,ts in sorted(by.items()) for t in random.Random("E103-unreached-native/"+f).sample(sorted(ts),min(8,len(ts))))
    spec=dict(code=digest(Path(__file__)),bank=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),
              source=digest(SOURCES/"registration.json"),actors={k:train["weights"][k] for k in DONORS},pilot=pilot,
              design="Only the 257 original training maps outside the physically confirmed 703-map bank. All three native "
              "online donors (dev34 overall, dev33 broad, dev32 service) each receive 32 sampled complete original rides "
              "at T=.25; first 16 are the matched lower-budget subset. Common random streams per map/episode across donors, "
              "unique independent streams across attempts. No intervention, rotated map, subgoal, replay prefix or planner. "
              "Start on up to eight missing native parents from every family. Expand to the remaining parents if at least four "
              "new geometries across three families finish on the pilot, or the second 16 trials alone unlock at least three "
              "additional maps across three families beyond all donors' first 16. Verify the shortest newly observed original "
              "success from A in immutable native physics. Preregister a new coverage comparison against the closed 703 bank "
              "only for >=12 newly reached parents across four families. All-failure tapes, trial costs, true per-actor wins "
              "and nested group-size coverage are retained. The official metric remains one greedy ride on each native dev map.")
    course.register(OUT/"registration.json",spec)
    nets={}
    for k in DONORS:
        p=HERE/train["sources"][k]/"weights.pt"
        assert digest(p)==spec["actors"][k]
        net=Navigator().eval()
        net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["state"])
        nets[k]=net
    counts=defaultdict(Counter)
    add={}
    group16=set()
    files={}
    for phase,ids in (("pilot",pilot),("remaining",sorted(set(remaining)-set(pilot)))):
        if phase=="remaining" and not read(OUT/"pilot.json")["expand"]: break
        for t in ids:
            if (HERE/"verified-target.json").exists(): return
            row=tasks[t]
            files[t]={}
            found=[]
            for k,net in nets.items():
                path=OUT/"cases"/t/(k+".json")
                if not path.exists():
                    records=collect(net,row,[f"E103-original-unreached/{t}/{j}" for j in range(32)])
                    course.register(path,dict(task=t,actor=spec["actors"][k],rides=records))
                d=read(path)
                assert d["task"]==t and d["actor"]==spec["actors"][k] and len(d["rides"])==32
                files[t][k]=digest(path)
                for n in (16,32):
                    rs=d["rides"][:n]
                    assert all(r["name"]==row["name"] and r["shortest"]==row["feasible_length"] for r in rs)
                    nw=sum(r["success"] for r in rs)
                    counts[k+"-"+str(n)].update(maps=1,won=nw>0,rides=n,winning_rides=nw,commands=sum(r["steps"] for r in rs),
                                               varied=min(r["actual_return"] for r in rs)!=max(r["actual_return"] for r in rs))
                    if n==16 and nw: group16.add(t)
                found.extend((r["steps"],r["commands"],k,j,r) for j,r in enumerate(d["rides"]) if r["success"])
            if found:
                _,_,k,j,r=min(found,key=lambda v:v[:4])
                env=course.CourseRide(row)
                for i,a in enumerate(r["commands"],1): assert env.step(int(a))[1]==(i==r["steps"])
                assert env.record()==r
                add[t]=dict(actor=k,replicate=j,record=r)
        if phase=="pilot":
            extra=set(add)-group16
            fam=lambda ts:{tasks[t]["family"] for t in ts}
            gate=(len(add)>=4 and len(fam(add))>=3) or (len(extra)>=3 and len(fam(extra))>=3)
            course.register(OUT/"pilot.json",dict(registration=digest(OUT/"registration.json"),maps=len(ids),first16=len(group16),
                            all32=len(add),families=sorted(fam(add)),late_only=len(extra),late_families=sorted(fam(extra)),expand=gate))
            print("Native retry pilot",len(ids),len(group16),len(add),gate,flush=True)
    families=sorted({tasks[t]["family"] for t in add})
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),maps=len(files),counts=counts,files=files,
                    union16=len(group16),union32=len(add),families=families,prior=703,coverage=703+len(add),new=add,
                    training_eligible=len(add)>=12 and len(families)>=4))
    print("Native retries full result",len(files),len(group16),len(add),families,"native bank",703+len(add),flush=True)


if __name__=="__main__":
    main()
