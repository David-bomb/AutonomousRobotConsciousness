"""Со сменой лидера повторить попытки на исходных учебных картах без единого найденного финиша."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch

from frontier_data import FOLDER, shape
from native_success_inventory import OUT as ARCHIVE
from native_suffix_probe import PARENT
from orientation_exploration import OUT as FIRST, action_map, collect, transformed
from protocol import HERE, course, digest, read
from policy_impl import Navigator

OUT=HERE/"leader-reexploration"
PARENTS={"old25":PARENT,"online28":HERE/"runs/grpo-g4-elite-warm-s95002-elite-transfer/65536"}


def register():
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    earlier=read(FIRST/"expansion-result.json")
    solved=set(read(ARCHIVE/"success-inventory.json")["best"])|set(earlier["new_native_wins"])
    remaining=sorted(set(tasks)-solved)
    assert len(remaining)==387 and len(solved)==573
    by_family=defaultdict(list)
    for tid in remaining:
        by_family[tasks[tid]["family"]].append(tid)
    pilot=[]
    for family,options in sorted(by_family.items()):
        pilot.extend(random.Random("E103-leader-reexplore/"+family).sample(options,min(8,len(options))))
    weights={name:digest(path/"weights.pt") for name,path in PARENTS.items()}
    for name,path in PARENTS.items():
        replay=read(path/"dev-native-cpu-replay.json")
        assert replay["weights"]==weights[name] and replay["dev"]==int(name[-2:])
    reg=dict(train=digest(FOLDER/"train.json"),first=digest(FIRST/"expansion-result.json"),weights=weights,pilot=pilot,
             remaining=sorted(set(remaining)-set(pilot)),code=digest(Path(__file__)),
             comparison="32 new stochastic rides per policy per previously unsolved native training map at T=.25; four per D4 orientation with the same fresh per-trial uniform stream for both policies. Compare the old 25 and the independently replayed online 28. Physically undo every successful rotation and certify on the true original. Neither policy changes during acquisition.",
             gate="Continue from pilot on the remaining parents only if at least five native training maps newly finish across both arms and at least two finish only with online28. Preserve previous 573-map corpus for its registered comparison.",
             control="Old25 also receives fresh random streams, controlling for additional retries from the same donor.")
    course.register(OUT/"registration.json",reg)
    return tasks,reg


def acquire(tid,row,nets,split):
    dest=OUT/split/(tid+".json")
    if not dest.exists():
        arms={}
        for name,net in nets.items():
            records=[]
            certified=[]
            for ori in range(8):
                mirror,turns=divmod(ori,4)
                variant=transformed(row,turns,bool(mirror))
                assert shape(variant["grid"])==row["geometry"] and "train" in row["name"]
                tapes=collect(net,variant,[f"E103-reexplore/{tid}/{ori}/{j}" for j in range(4)])
                mapping=action_map(turns,bool(mirror))
                for j,tape in enumerate(tapes):
                    if not tape["success"]:
                        continue
                    env=course.CourseRide(row)
                    for i,cmd in enumerate(tape["commands"],1):
                        assert env.step(mapping.index(int(cmd)))[1]==(i==tape["steps"])
                    native=env.record()
                    assert all(native[k]==tape[k] for k in ("status","actual_return","steps","shortest","bumps","refuels","repairs"))
                    certified.append(dict(orientation=ori,trial=j,native=native))
                records.extend(tapes)
            arms[name]=dict(rides=records,certified=certified)
        course.register(dest,dict(task=tid,arms=arms))
    data=read(dest)
    assert data["task"]==tid and set(data["arms"])==set(nets)
    return data,digest(dest)


def main():
    torch.set_num_threads(1)
    tasks,reg=register()
    nets={}
    for name,folder in PARENTS.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)["state"])
        nets[name]=net
    stats={}
    best={}
    for split in ("pilot","remaining"):
        counts=Counter()
        for tid in reg[split]:
            if (HERE/"verified-target.json").exists():
                return
            data,sha=acquire(tid,tasks[tid],nets,split)
            won={}
            options=[]
            for name,arm in data["arms"].items():
                cert=arm["certified"]
                won[name]=bool(cert)
                assert len(arm["rides"])==32 and sum(r["success"] for r in arm["rides"])==len(cert)
                counts[name+"_maps"]+=won[name]
                counts[name+"_episodes_won"]+=len(cert)
                counts[name+"_commands"]+=sum(r["steps"] for r in arm["rides"])
                counts["verified_commands"]+=sum(v["native"]["steps"] for v in cert)
                options.extend((v["native"]["steps"],v["native"]["commands"],name,j,v["native"]) for j,v in enumerate(cert))
            counts.update(maps=1,union=int(any(won.values())),both=int(all(won.values())),
                          old_only=int(won["old25"] and not won["online28"]),new_only=int(won["online28"] and not won["old25"]))
            if options:
                _,_,arm,trial,record=min(options,key=lambda o:o[:4])
                best[tid]=dict(family=tasks[tid]["family"],arm=arm,source=sha,trial=trial,phase=split,native=record)
        stats[split]=counts
        if split=="pilot":
            gate=counts["union"]>=5 and counts["new_only"]>=2
            course.register(OUT/"pilot-result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,expand=gate))
            print("Acquisition pilot",dict(counts),gate,flush=True)
            if not gate:
                break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),counts=stats,additional_native=best,
                    union_with_previous=573+len(best)))
    print("New-leader acquisition",dict(stats),573+len(best),flush=True)


if __name__=="__main__":
    main()
