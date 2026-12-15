"""Инвентаризация реальных исходных финишей по фиксированной границе 256 снимков."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from achieved34_train import OUT as NEW
from frontier_data import FOLDER
from iterated_native_data import OUT as OLD
from leader_reexplore import OUT as EXTRA
from native_success_inventory import OUT as ORIGINAL
from orientation_exploration import OUT as EXPANSION
from paired_policy_suffix import OUT as PAIRED
from protocol import HERE, course, digest, read

OUT=HERE/"native-archive-256"


def original_routes():
    base=read(ORIGINAL/"success-inventory.json")["best"]
    added=read(EXPANSION/"expansion-result.json")["new_native_wins"]
    extra=read(EXTRA/"complete.json")["additional_native"]
    assert set(base).isdisjoint(added) and set(base).union(added).isdisjoint(extra)
    return base|{t:v["native"] for t,v in added.items()}|{t:v["native"] for t,v in extra.items()}


def main():
    if (HERE/"verified-target.json").exists(): return
    boundary=HERE/"through-leader-family-verification.json"
    previous=original_routes()
    native={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    split=read(OLD/"banks.json")
    assert len(previous)==655 and set(previous)==set(split["old"]+split["added"]) and set(previous)<=native.keys()
    spec=dict(code=digest(Path(__file__)),verification=digest(boundary),previous=digest(OLD/"banks.json"),
              stock=digest(FOLDER/"train.json"),sampled=digest(NEW/"result.json"),paired=digest(PAIRED/"result.json"),
              design="Within each audited branch read just the latest verified training prefix ending at the 256-snapshot cutoff, selecting exact native960 task IDs and unchanged native A/B/stocks. Also consider the independently collected native online34 1+8 train rides and the physical single-switch training suffixes of online28/34. Start with the full registered 655 native win bank. Compare shortest observed native success, breaking ties by command string; replay every selected original action tape physically from A. No dev, held, stage or modified-goal action tapes admitted.",
              gate="Open a matched data comparison if at least 25 additional native training maps across four families are recovered, or if on the same previous 655 maps at least 60 routes spanning four families are shortened by at least 10% and two commands. Compare map coverage separately from improvements on the same starts.")
    course.register(OUT/"registration.json",spec)
    best={tid:dict(source="previous",record=r) for tid,r in previous.items()}
    attempts=defaultdict(Counter)
    hashes={}
    def observe(tid,r,source,locator):
        assert r["name"]==native[tid]["name"] and r["shortest"]==native[tid]["feasible_length"]
        attempts[source].update(trips=1,wins=r["success"],commands=r["steps"])
        if not r["success"]: return
        assert r["status"]=="SUCCESS" and r["steps"]==len(r["commands"]) and .85-1e-8<=r["actual_return"]<=1
        old=best.get(tid)
        if old is None or (r["steps"],r["commands"])<(old["record"]["steps"],old["record"]["commands"]):
            best[tid]=dict(source=source,locator=locator,record=r)
    cutoffs={}
    for point in read(boundary)["results"]:
        name=point["branch"]
        if name not in cutoffs or point["budget"]>cutoffs[name]["budget"]: cutoffs[name]=point
    assert len(cutoffs)==134
    for name,p in sorted(cutoffs.items()):
        if (HERE/"verified-target.json").exists(): return
        parent=HERE/"runs"/name
        s=read(parent/str(p["budget"])/"summary.json")
        assert s["weights"]==p["weights"] and s["commands"]==p["commands"]
        h=sha256()
        with (parent/"groups.jsonl").open("rb") as file:
            for i in range(1,s["groups"]+1):
                line=file.readline()
                h.update(line)
                g=json.loads(line)
                assert i==g["group"]
                if g["task"] in native:
                    for j,r in enumerate(g["rides"]): observe(g["task"],r,"online",[name,i,j])
        assert g["commands"]==p["commands"]
        hashes[name]=dict(prefix=h.hexdigest(),groups=s["groups"],commands=p["commands"])
    labels=read(NEW/"result.json")["labels"]
    forks=read(PAIRED/"result.json")["cases"]
    for tid in sorted(native):
        if (HERE/"verified-target.json").exists(): return
        f=NEW/"cases"/(tid+".json")
        assert digest(f)==labels[tid]["tape"]
        d=read(f)
        for j,r in enumerate([d["greedy"],*d["sampled"]]): observe(tid,r,"sampled34",j)
        f=PAIRED/"cases"/(tid+".json")
        assert digest(f)==forks[tid]
        d=read(f)
        for k in ("old","new"):
            for j,case in enumerate(d[k]): observe(tid,case["record"],"switched",[k,j])
    improved=[]
    additions=[]
    stats=defaultdict(Counter)
    for tid,b in sorted(best.items()):
        env=course.CourseRide(native[tid])
        r=b["record"]
        for i,c in enumerate(r["commands"],1): assert env.step(int(c))[1]==(i==r["steps"])
        true=env.record()
        assert true["success"] and all(r[k]==v for k,v in true.items())
        b["record"]=true
        new=tid not in previous
        saved=0 if new else previous[tid]["steps"]-r["steps"]
        shorter=not new and saved>=2 and 10*saved>=previous[tid]["steps"]
        if new: additions.append(tid)
        if shorter: improved.append(tid)
        for k in ("all",native[tid]["family"]):
            stats[k].update(maps=1,new=new,shortened=saved>0,substantially_shortened=shorter,
                            commands_saved=saved,replayed_commands=true["steps"])
    diverse=lambda ids:len({native[t]["family"] for t in ids})>=4
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),prefixes=hashes,stats=stats,sources=attempts,
                    new=additions,shortened=improved,expansion_eligible=len(additions)>=25 and diverse(additions),
                    shorter_eligible=len(improved)>=60 and diverse(improved),best=best))
    print("Physical native bank",dict(stats["all"]),"source exposures",dict(attempts),flush=True)


if __name__=="__main__": main()
