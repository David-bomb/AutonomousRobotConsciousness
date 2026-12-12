"""Сравнить семь поворотов и отражений с семью повторными поездками на картах обучения."""
from collections import Counter
from pathlib import Path
import torch

from early_family39 import LEADER
from early39_expand import OUT as BANK
from early39_forks import OUT as PILOT
from frontier_data import FOLDER
from leader39_own_choices import OUT as ORIGINAL
from leader39_recoverability import OUT as STOCH
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from rotation_probe import transformed,action_map
from train_policy_drift import network

OUT=HERE/"orbit39"
FIELDS=("success","status","steps","shortest","actual_return","bumps","refuels","repairs")


def register():
    spec=dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),source=digest(ORIGINAL/"result.json"),
              train=digest(FOLDER/"train.json"),stochastic=digest(STOCH/"result.json"),
              transform=digest(HERE/"rotation_probe.py"),runner=digest(HERE/"retry_candidates.py"),
              decisions=digest(BANK/"data.json"),panels=read(PILOT/"registration.json")["panels"],
              design="For each original train map compare the same frozen policy with native greedy plus "
                     "seven native T=.25 attempts (first seven fixed) versus native greedy plus seven "
                     "other dihedral views each greedy on its own physical map. Invert all seven entire "
                     "tapes and verify every native terminal outcome. Store all wins, losses, trial and "
                     "verification command counts. Check 120 pilot, then remaining 840 if >=10 pilot "
                     "greedy failures are rescued by a different orientation. Consider a larger full "
                     "route bank if at least 25 additional parents across >=4 families beyond the 231 "
                     "known train repairs can be won on confirmation. New versus stochastic separately. "
                     "All scoring after this diagnostic on original untransformed view only.")
    course.register(OUT/"registration.json",spec)
    return spec


def physical(row,ori,tape):
    mirror,turns=divmod(ori,4)
    mapping=action_map(turns,bool(mirror))
    env=course.CourseRide(row)
    for i,cmd in enumerate(tape["commands"],1):
        assert env.step(mapping.index(int(cmd)))[1]==(i==tape["steps"])
    actual=env.record()
    assert all(tape[k]==actual[k] for k in FIELDS)
    return actual


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    spec=register()
    net=network(LEADER/"weights.pt")
    labels=read(STOCH/"result.json")["labels"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    fixes={p["task"] for p in read(BANK/"data.json")["parents"] if p["helpful"]}
    old=read(ORIGINAL/"result.json")["cases"]
    assert len(tasks)==960 and set(tasks)==old.keys() and len(fixes)==231
    verified={}
    panels={}
    for name,ids in spec["panels"].items():
        stats=Counter()
        more=Counter()
        wins=Counter()
        for start in range(0,len(ids),4):
            if (HERE/"verified-target.json").exists(): return
            group=ids[start:start+4]
            dest=OUT/name/f"{start:04d}.json"
            if not dest.exists():
                variants=[transformed(tasks[t],i%4,bool(i//4)) for t in group for i in range(1,8)]
                tapes=rides(net,variants,0.,SEED)
                records={}
                for j,t in enumerate(group):
                    rotated=tapes[j*7:j*7+7]
                    assert len(rotated)==7
                    original=[physical(tasks[t],i,z) for i,z in enumerate(rotated,1)]
                    records[t]=dict(rotated=rotated,native=original)
                course.register(dest,records)
            verified[str(dest.relative_to(OUT).as_posix())]=digest(dest)
            saved=read(dest)
            assert set(saved)==set(group)
            for tid in group:
                row=tasks[tid]
                oldfile=ORIGINAL/"cases"/(tid+".json")
                control=STOCH/"sampled"/(tid+".json")
                assert digest(oldfile)==old[tid] and digest(control)==labels[tid]["tape"]
                base=read(oldfile)["base"]
                native=read(control)[:7]
                replay=saved[tid]["native"]
                assert all(x["name"]==row["name"] for x in [base,*native,*replay])
                origin=bool(base["success"])
                a,b=(any(z["success"] for z in group_tapes) for group_tapes in (replay,native))
                new=not origin and a and tid not in fixes
                n=sum(z["success"] for z in replay)
                stats.update(maps=1,greedy=origin,rotated_rescue=not origin and a,native_rescue=not origin and b,
                             only_rotated=not origin and a and not b,only_sampled=not origin and b and not a,
                             additional=new,new_not_sampled=new and not b,rotated_wins=n,
                             sampled_wins=sum(x["success"] for x in native),
                             rotated_commands=sum(x["steps"] for x in replay),
                             verification_commands=sum(x["steps"] for x in replay),
                             sampled_commands=sum(x["steps"] for x in native))
                if new: more[row["family"]]+=1
                wins[str(int(origin)+n)]+=1
        panels[name]=dict(counts=stats,additional=more,win_histogram=wins)
        course.register(OUT/(name+".json"),panels[name])
        print(name,dict(stats),dict(more),flush=True)
        if name=="pilot" and stats["rotated_rescue"]<10: break
    outcome=dict(registration=digest(OUT/"registration.json"),panels=panels,files=verified,
                 eligible="confirmation" in panels and stats["additional"]>=25 and len(more)>=4)
    course.register(OUT/"result.json",outcome)


if __name__=="__main__": main()
