"""В исходном курсе изменить только источник четырёх приоритетных задач из десяти."""
from collections import Counter
from pathlib import Path
import sys
import torch

import leader_family as base
from leader41_recoverability import OUT as TRIAL
from protocol import HERE, SEED, METHODS,course, digest, read
import service_family41 as old
from service_leaf_replication import WINNER
from service_leaf_training import TARGET

OUT=HERE/"family41-refresh"
ORIGIN="leaves41-fresh"
REPEAT=SEED+2


class FreshSchedule(base.NativeFamilySchedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        labels=read(TRIAL/"result.json")["labels"]
        grouped={}
        for row in pools["native"]:
            if labels[row["task_id"]]["kind"]=="recoverable":
                grouped.setdefault(row["family"],[]).append(row["task_id"])
        assert len(grouped)==10 and sum(map(len,grouped.values()))==214
        self.strata["recoverable"]=grouped


def spec():
    return dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,repeat=REPEAT,old=digest(old.OUT/"registration.json"),
                shared_code=digest(HERE/"service_family41.py"),source=digest(WINNER/"weights.pt"),calibration=digest(TRIAL/"result.json"),
                old_check=digest(old.OUT/"check.json"),methods=METHODS,groups=old.GROUPS,budgets=old.STEPS,lr=.000025,epochs=2,temperature=.25,
                design="Same six objectives, warm 41, one-start groups and budgets. Relative to phase 89 replace only the list for four recoverable positions in every 10-start schedule. First eight samples choose tasks, second eight only confirm the selection criterion and never enter the deck. No samples passed to GRPO. Compare every budget with the phase 89 receipt. If a new peak above 41 beats the matched original arm at that budget, repeat both courses at seed 95004 through its budget. Stop on independently verified online dev>=50.")


def check():
    course.register(old.OUT/"registration.json",old.spec())
    trial=read(TRIAL/"result.json")
    assert trial["eligible"] and trial["changed"]>=40 and trial["family_macro"]["fresh"]-trial["family_macro"]["old"]>=.05
    assert trial["registration"]==digest(TRIAL/"registration.json")
    assert read(TRIAL/"registration.json")["weights"]==digest(WINNER/"weights.pt")
    pools,rows=old.pools_and_rows()
    greedy={}
    for f,h in read(HERE/"leaf41-native/95002/result.json")["files"].items():
        path=HERE/"leaf41-native/95002"/f
        assert digest(path)==h
        for ride in read(path):greedy[ride["name"]]=ride["success"]
    count=Counter()
    for row in pools["native"]:
        t=row["task_id"]
        d=trial["labels"][t]
        path=TRIAL/"sampled"/(t+".json")
        assert "train" in row["name"] and digest(path)==d["tape"]
        data=read(path)
        assert len(data)==16 and all(z["name"]==row["name"] for z in data)
        a,b=[sum(z["success"] for z in items) for items in (data[:8],data[8:])]
        assert (a,b)==(d["sampled_wins"],d["independent_wins"])
        assert (not greedy[row["name"]] and a>0)==(d["kind"]=="recoverable")
        count.update(episodes=16,commands=sum(z["steps"] for z in data),wins=a+b)
    assert count==trial["counts"]
    for seed in (SEED,REPEAT):
        prior=base.NativeFamilySchedule(pools,seed)
        after=FreshSchedule(pools,seed)
        assert set(prior.strata)==set(after.strata)
        assert all(prior.strata[k]==after.strata[k] for k in prior.strata if k!="recoverable")
        assert prior.order.getstate()==after.order.getstate()
        assert prior.strata["recoverable"]!=after.strata["recoverable"]
    course.register(OUT/"registration.json",spec())
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),verified=count,old=222,fresh=214))
    print("Verified",count,flush=True)


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (old.OUT/"complete.json").exists() and torch.cuda.is_available()
    course.register(old.OUT/"registration.json",old.spec())
    course.register(OUT/"registration.json",spec())
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    pools,rows=old.pools_and_rows()
    ref=read(old.OUT/"complete.json")
    old_scores={(p["method"],p["group"],p["budget"]):p for p in ref["outcomes"] if p["seed"]==SEED}
    assert len(old_scores)==len(METHODS)*len(old.GROUPS)*len(old.STEPS)
    def run(m,g,b,seed,refresh=True):
        name=ORIGIN if refresh else old.ORIGIN
        scheduler=FreshSchedule if refresh else base.NativeFamilySchedule
        trial=digest(TRIAL/"result.json") if refresh else old.spec()["frontier"]
        p=old.point(name,WINNER,scheduler,trial,pools,rows,m,g,b,seed)
        course.register(OUT/"points"/f"{name}-{m}-g{g}-{seed}-{b}.json",p)
        return p
    points=[]
    for b in old.STEPS:
        for g in old.GROUPS:
            for m in METHODS:
                q=old_scores[m,g,b]
                prior=HERE/"runs"/f"{m}-g{g}-{old.ORIGIN}-s{SEED}-{base.FRONT}"/str(b)
                assert q["receipt"]==digest(prior/"summary.json") and q["weights"]==digest(prior/"weights.pt")
                p=run(m,g,b,SEED)
                if TARGET.exists():return
                points.append(dict(**p,before=q["dev"],delta=p["dev"]-q["dev"]))
    best=max(points,key=old.rank)
    repeated=[]
    if best["dev"]>41 and best["delta"]>0:
        for b in old.STEPS:
            for refresh in (False,True):
                repeated.append(run(best["method"],best["group"],b,REPEAT,refresh))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),source=digest(old.OUT/"complete.json"),
        best=best,outcomes=points,repeat=repeated))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else:raise SystemExit("Use --check or no arguments")
