"""Отделить выбор команды, дальнейшее управление и доступность развилки из исходного A."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch

from frontier_data import FOLDER
from full_native_release import OUT as TRACES
from full_native_release_data import OUT as STUDENTS, signature
from full_native_release_student import ARMS, draw_decks
from orientation37_transfer import PARENT
from protocol import HERE, course, digest, read
from teacher_fork_probe import choose_many, drive
from train_policy_drift import network

OUT = HERE / "full-release-attribution"


def main():
    torch.set_num_threads(1)
    roots = {k:STUDENTS/k/"models/warm/2048" for k in ARMS}
    spec=dict(code=digest(Path(__file__)), data=digest(STUDENTS/"data.json"), labels=digest(STUDENTS/"labels.json"),
              trace=digest(TRACES/"result.json"), treatment=digest(STUDENTS/"treatment.json"),
              selection=digest(STUDENTS/"nominations.json"), source=digest(PARENT/"weights.pt"),
              weights={k:digest(f/"weights.pt") for k,f in roots.items()}, design=
              "Freeze all four equal-2048-step students. On all 487 labelled native train parents run each free "
              "from A. For each of 666 authentic native contexts restore its exact prestep state and compare (1) "
              "winning command agreement, (2) actual outcome of the student's one command with original 37 driving "
              "afterwards, using authenticated old records for either previously tested action, (3) actual terminal "
              "outcome when the student drives all the way from the exact prefix. Separately count visits to the "
              "same encoded state in its own free ride. Report never-shown versus nested-82 contexts and helpful/"
              "protective strata, required earlier deviations 0/1/2+. Preserve mixed outcomes and failed rides. "
              "One-action interventions are confined to original released training maps and are never dev scores.")
    course.register(OUT/"registration.json",spec)
    source=network(PARENT/"weights.pt")
    meta=read(STUDENTS/"data.json")["parents"]
    _,small,_,_=draw_decks(meta)
    small=set(small)
    labels=read(STUDENTS/"labels.json")["labels"]
    groups=defaultdict(list)
    for i,(tag,label) in enumerate(zip(meta,labels,strict=True)):
        assert tag["task"]==label["task"] and tag["step"]==label["step"]
        groups[label["task"]].append((i,label))
    assert len(groups)==487 and len(labels)==666
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    trace_hash=read(TRACES/"result.json")["files"]
    reports={}
    for arm,root in roots.items():
        net=network(root/"weights.pt")
        sums=defaultdict(Counter)
        natives=Counter()
        hashes={}
        for tid,entries in groups.items():
            if (HERE/"verified-target.json").exists(): return
            dest=OUT/arm/(tid+".json")
            if not dest.exists():
                f=TRACES/"cases"/(tid+".json")
                assert digest(f)==trace_hash[tid]
                records=read(f)["branches"]
                row=tasks[tid]
                cache={}
                teacher_cache={}
                path,free=drive(net,course.CourseRide(row),cache)
                seen={signature(v) for v in set(path)}
                cases=[]
                for i,c in entries:
                    old,new=(records[str(c[k])] for k in ("before","after"))
                    t=c["step"]
                    assert old["commands"][:t]==new["commands"][:t]
                    env=course.CourseRide(row)
                    for cmd in old["commands"][:t]: assert not env.step(int(cmd))[1]
                    v=env.view()
                    assert signature(v)==c["key"]
                    choose_many(net,[v],cache)
                    a=cache[v]
                    known={int(r["commands"][t]):r for r in (old,new)}
                    assert set(known)=={int(c["winner"]),int(c["losing"])}
                    if a in known:
                        single=known[a]
                    else:
                        fork=deepcopy(env)
                        single=fork.record() if fork.step(a)[1] else drive(source,fork,teacher_cache)[1]
                    after=drive(net,env,cache)[1]
                    assert single["commands"][:t+1]==after["commands"][:t+1]==old["commands"][:t]+str(a)
                    cases.append(dict(index=i,step=t,choice=a,seen=c["key"] in seen,one=single,student=after))
                course.register(dest,dict(source=digest(f),base=records["0"]["success"],free=free,cases=cases))
            d=read(dest)
            hashes[tid]=digest(dest)
            natives.update(n=1,won=d["free"]["success"],source=d["base"],
                           gained=d["free"]["success"] and not d["base"],lost=d["base"] and not d["free"]["success"])
            for z,(i,c) in zip(d["cases"],entries,strict=True):
                assert i==z["index"]
                new=z["student"]["success"]
                one=z["one"]["success"]
                depth=min(c["earlier_off_policy"],2)
                strata=("all","helpful" if c["helpful"] else "protective","nested" if i in small else "outside-nested",
                        f"depth-{depth}")
                for k in strata:
                    sums[k].update(n=1,saw=z["seen"],chosen=z["choice"]==int(c["winner"]),
                                   used_original_loser=z["choice"]==int(c["losing"]),
                                   one_wins=one,suffix_wins=new,suffix_gained=new and not one,
                                   suffix_lost=one and not new)
        assert sums["all"]["n"]==666 and sums["nested"]["n"]==82
        reports[arm]=dict(free=natives,restored=sums,files=hashes,dev=read(root/"summary.json")["dev"])
        print("Native complete-route transfer attribution",arm,dict(natives),dict(sums["all"]),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),models=reports))


if __name__=="__main__":
    main()
