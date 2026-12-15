"""Измерить все восемь действий в наблюдаемых точках, где онлайн-GRPO продолжал прежний ход."""
from collections import Counter,defaultdict
from pathlib import Path
import random

import torch

from achieved34_train import OUT as TRIPS
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from observed_reversals import OUT as REVERSE
from policy_impl import Navigator
from protocol import HERE,course,digest,read
from teacher_fork_probe import choose_many

OUT=HERE/"observed-eight-actions"


@torch.inference_mode()
def measure_missing(net,row,base,first):
    envs=[]
    slots=[]
    roots=[]
    for j,fork in enumerate(first):
        k=fork["step"]
        assert base["commands"][k]==str(fork["straight"])
        for a in range(8):
            if a in (fork["straight"],fork["reverse"]): continue
            e=course.CourseRide(row)
            for c in base["commands"][:k]: assert not e.step(int(c))[1]
            roots.append(e.view())
            envs.append(e)
            slots.append((j,a))
    cache={}
    choose_many(net,roots,cache)
    active=[]
    for i,((j,a),e,v) in enumerate(zip(slots,envs,roots,strict=True)):
        assert cache[v]==first[j]["straight"]
        if not e.step(a)[1]: active.append(i)
    while active:
        views=[envs[i].view() for i in active]
        choose_many(net,views,cache)
        active=[i for i,v in zip(active,views,strict=True) if not envs[i].step(cache[v])[1]]
    missing=[{} for _ in first]
    for (j,a),e in zip(slots,envs,strict=True):
        rr=e.record()
        k=first[j]["step"]
        assert rr["commands"].startswith(base["commands"][:k]+str(a)) and rr["name"]==base["name"]
        missing[j][str(a)]=rr
    return missing


def summarize(base,first,new):
    c=Counter(maps=1,greedy_maps=base["success"],roots=len(first))
    pre=bool(base["success"] or any(f["ride"]["success"] for f in first))
    full=pre
    best=base if base["success"] else None
    for f,extra in zip(first,new,strict=True):
        assert set(extra)=={str(a) for a in range(8) if a not in (f["straight"],f["reverse"])}
        all_r={**extra,str(f["straight"]):base,str(f["reverse"]):f["ride"]}
        valid=[r for r in all_r.values() if r["success"]]
        for r in valid:
            if best is None or (r["steps"],r["commands"])<(best["steps"],best["commands"]): best=r
        extra_wins=any(r["success"] for r in extra.values())
        fresh=extra_wins and not base["success"] and not f["ride"]["success"]
        c.update(new_trials=len(extra),new_commands=sum(r["steps"] for r in extra.values()),
                 wins_new_actions=sum(r["success"] for r in extra.values()),new_signal_roots=fresh,
                 mixed_roots=0<len(valid)<8,all_fail=not valid,all_finish=len(valid)==8,
                 multiple_winners=len(valid)>1,only_one_winner=len(valid)==1)
        full=full or bool(valid)
    c.update(reverse_coverage=pre,all_eight_coverage=full,added_maps=full and not pre)
    assert bool(best)==full
    return c,best


def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    data=read(REVERSE/"result.json")
    assert data["eligible"]
    by=defaultdict(list)
    for t,r in tasks.items(): by[r["family"]].append(t)
    pilot=sorted(t for f,ids in sorted(by.items()) for t in random.Random("E103-six-more-native/"+f).sample(sorted(ids),12))
    spec=dict(driver=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),donor=digest(PARENT/"weights.pt"),
              original=digest(TRIPS/"result.json"),first=digest(REVERSE/"result.json"),pilot=pilot,
              design="Use the same previously selected 5529 public repeated-direction decision points on genuine native train trajectories. Reuse exactly the recorded greedy and reverse results. At each point execute each of the other six commands from its true physical prefix, then continue with the same frozen greedy network until ordinary termination. Record every new action tape; distinguish their physical cost from reused outcomes. Start on 120 predetermined training geometries, twelve per family. Expand to the remaining 840 only if the other six actions yield at least six additional finished native maps across three families beyond original-or-reverse, or at least 25 additional informative roots across three families where both old actions failed. On completion report binary outcomes, soft reward differences, multiple winning actions and map coverage. The retrospective best action is a data-collection statistic. All-eight action rollouts and analysis are restricted to original training maps; the deployed actor always chooses once from its ordinary public view.")
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    totals=Counter()
    families=defaultdict(Counter)
    best={}
    for phase,ids in (("pilot",pilot),("remaining",sorted(set(tasks)-set(pilot)))):
        if phase=="remaining" and not read(OUT/"pilot.json")["eligible"]: break
        for t in ids:
            if (HERE/"verified-target.json").exists(): return
            row=tasks[t]
            source=TRIPS/"cases"/(t+".json")
            early=REVERSE/"cases"/(t+".json")
            base=read(source)["greedy"]
            reference=read(early)
            assert reference["baseline"]==digest(source)
            first=reference["forks"]
            output=OUT/"cases"/(t+".json")
            if not output.exists():
                course.register(output,dict(task=t,original=digest(source),reverse=digest(early),missing=measure_missing(net,row,base,first)))
            stored=read(output)
            assert stored["task"]==t and stored["original"]==digest(source) and stored["reverse"]==digest(early)
            count,r=summarize(base,first,stored["missing"])
            totals.update(count)
            families[row["family"]].update(count)
            if r: best[t]=r
        if phase=="pilot":
            mf=sum(c["added_maps"]>0 for c in families.values())
            rf=sum(c["new_signal_roots"]>0 for c in families.values())
            gate=(totals["added_maps"]>=6 and mf>=3) or (totals["new_signal_roots"]>=25 and rf>=3)
            course.register(OUT/"pilot.json",dict(registration=digest(OUT/"registration.json"),eligible=gate,totals=totals,
                            added_families=mf,signal_families=rf))
            print("Six more native actions, pilot",dict(totals),"eligible",gate,flush=True)
    assert totals["all_eight_coverage"]==len(best) and totals["new_trials"]==6*totals["roots"]
    if len(best) and totals["maps"]==960:
        assert totals["roots"]==data["totals"]["selected"] and totals["reverse_coverage"]==279+len(data["parents"]["reverse"])
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,by_family=families,best=best))
    print("Physical native action values",dict(totals),flush=True)


if __name__=="__main__":
    main()
