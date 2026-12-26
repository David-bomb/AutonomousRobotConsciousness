"""На непройденных исходных учебных картах сравнить новые одиночные развороты с повторной поправкой."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch

from achieved34_train import OUT as TRIPS
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from maze.grid import destination
from observed_reversals import INVERSE, OUT as FIRST, forks
from policy_impl import MOVES,Navigator
from protocol import HERE,course,digest,read
from refresh_native_inventory import OUT as ARCHIVE

OUT=HERE/"second-observed-reversal"


def candidates(row,ride,earliest,excluded):
    env=course.CourseRide(row)
    bins=defaultdict(list)
    seen=set()
    for j,c in enumerate(ride["commands"]):
        v=env.view()
        a=int(c)
        if j>=earliest and v not in seen and j not in excluded and v.moved and v.last_move==MOVES[a]:
            exits=[i for i,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None]
            assert INVERSE[a] in exits
            kind="straight-blocked" if a not in exits else "two-exits" if len(exits)==2 else "junction"
            bins[kind].append((j,kind,INVERSE[a]))
        seen.add(v)
        assert env.step(a)[1]==(j+1==ride["steps"])
    assert env.record()==ride
    return bins


def sample(bins,rng,n):
    groups=[rng.sample(v,len(v)) for _,v in sorted(bins.items())]
    rng.shuffle(groups)
    selected=[]
    while len(selected)<n and any(groups):
        for g in groups:
            if g:
                selected.append(g.pop())
                if len(selected)==n: break
    return selected


def try_map(net,row,base,first):
    tid=row["task_id"]
    rng=random.Random("E103-native-second-reversal/"+tid)
    single=sample(candidates(row,base,0,{x["step"] for x in first}),rng,8)
    arm0=forks(net,row,base,single)
    idx=list(range(len(first)))
    rng.shuffle(idx)
    taken=[]
    arm1=[]
    for j in idx[:2]:
        previous=first[j]
        ride=previous["ride"]
        assert not ride["success"]
        k=previous["step"]
        follow=sample(candidates(row,ride,k+1,set()),rng,4)
        taken.append(dict(index=j,first_step=k,candidates=len(follow)))
        for result in forks(net,row,ride,follow):
            assert result["step"]>k and result["ride"]["commands"][k]==str(previous["reverse"])
            arm1.append(dict(first_index=j,first_step=k,**result))
    rng.shuffle(arm0)
    rng.shuffle(arm1)
    return dict(task=tid,first_choices=taken,single=arm0,double=arm1,matched=min(len(arm0),len(arm1)))


def main():
    torch.set_num_threads(1)
    prior=read(FIRST/"result.json")
    assert prior["eligible"] and prior["totals"]["baseline_wins"]==279
    archive=read(ARCHIVE/"result.json")["best"]
    spec=dict(code=digest(Path(__file__)),previous=digest(FIRST/"result.json"),archive=digest(ARCHIVE/"result.json"),
              bank=digest(FOLDER/"train.json"),donor=digest(PARENT/"weights.pt"),seed_scheme="E103-native-second-reversal/<native train task ID>",
              design="Start with the exact native greedy tape and up to 12 first-round trials per parent. For all still-unsolved original training maps, test additional single reversals at up to eight previously untried opportunities versus up to two uniformly selected failed first-reversal tapes with up to four further visible opportunities each. In every case the unchanged donor would repeat its previous successful direction. Sample without replacement, cycle observable wall/passage/junction strata, then randomize completed per-map arm lists before comparing equal first m attempts, m=min(counts). Keep leftover attempts as unmatched discovery. Only training data; no access to reserves, solver labels or held outcomes for collecting actions. All candidates run physically to native termination. Record the union of actual native successes, including first-round additions to the old 680-parent bank. Coverage over interventions describes data collection, never the deployed single greedy policy.")
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    totals=Counter()
    families=defaultdict(Counter)
    additions={}
    new_by_round=defaultdict(list)
    best={}
    for row in read(FOLDER/"train.json")["native"]:
        if (HERE/"verified-target.json").exists(): return
        tid=row["task_id"]
        base=read(TRIPS/"cases"/(tid+".json"))["greedy"]
        first=read(FIRST/"cases"/(tid+".json"))["forks"]
        wfirst=[x["ride"] for x in first if x["ride"]["success"]]
        pre=bool(wfirst or base["success"])
        values=Counter(maps=1,native=base["success"],first_round=pre,remaining=not pre)
        successes=[("first",r) for r in wfirst]
        if base["success"]: successes.append(("greedy",base))
        if not pre:
            f=OUT/"cases"/(tid+".json")
            if not f.exists(): course.register(f,try_map(net,row,base,first))
            case=read(f)
            assert case["task"]==tid
            m=case["matched"]
            matched={}
            for arm in ("single","double"):
                rows=case[arm]
                wins=[x["ride"] for x in rows if x["ride"]["success"]]
                successes.extend((arm,r) for r in wins)
                matched[arm]=any(x["ride"]["success"] for x in rows[:m])
                values.update({arm+"_trials":len(rows),arm+"_commands":sum(x["ride"]["steps"] for x in rows),
                               arm+"_won_maps":bool(wins),arm+"_matched_won":matched[arm],arm+"_wins":len(wins)})
            values.update(matched_support=m>0,matched_each=m,matched_both=all(matched.values()),
                          new_after_second=bool(successes))
        if successes:
            choice=min(successes,key=lambda p:(p[1]["steps"],p[1]["commands"]))
            best[tid]=dict(source=choice[0],record=choice[1])
            if tid not in archive:
                additions[tid]=best[tid]
                new_by_round["first" if pre else "second"].append(tid)
        for c in (totals,families[row["family"]]): c.update(values)
    assert totals["first_round"]==279+len(prior["parents"]["reverse"]) and len(best)==totals["first_round"]+totals["new_after_second"]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,by_family=families,
                    coverage=len(best),archive_union=len(set(archive)|set(best)),new_by_round=new_by_round,additions=additions,best=best))
    print("Physical retry collection",dict(totals),"coverage",len(best),"union",len(set(archive)|set(best)),flush=True)


if __name__=="__main__":
    main()
