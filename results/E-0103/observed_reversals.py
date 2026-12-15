"""Сравнить продолжение прежнего хода с одним разворотом, используя только видимые признаки и настоящие учебные исходы."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch

from achieved34_train import OUT as BANK
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from maze.grid import destination
from policy_impl import MOVES, Navigator
from protocol import HERE, course, digest, read
from teacher_fork_probe import choose_many

OUT=HERE/"observed-reversals"
INVERSE={a:next(j for j,n in enumerate(MOVES) if n.value==(-m.value[0],-m.value[1])) for a,m in enumerate(MOVES)}


def select(row,record):
    ride=course.CourseRide(row)
    bins=defaultdict(list)
    seen=set()
    for i,c in enumerate(record["commands"]):
        v=ride.view()
        a=int(c)
        if v.moved and v.last_move==MOVES[a] and v not in seen:
            exits=[j for j,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None]
            assert INVERSE[a] in exits
            kind="straight-blocked" if a not in exits else "two-exits" if len(exits)==2 else "junction"
            assert kind!="junction" or len(exits)>=3
            bins[kind].append((i,kind,INVERSE[a]))
        seen.add(v)
        assert ride.step(a)[1]==(i+1==record["steps"])
    assert ride.record()==record
    rng=random.Random("E103-straight-reverse/"+row["task_id"])
    selected=[item for kind,items in sorted(bins.items()) for item in rng.sample(items,min(4,len(items)))]
    return sorted(selected)


@torch.inference_mode()
def forks(net,row,record,points):
    envs=[course.CourseRide(row) for _ in points]
    cache={}
    roots=[]
    for env,(k,kind,alt) in zip(envs,points,strict=True):
        for c in record["commands"][:k]:
            assert not env.step(int(c))[1]
        roots.append(env.view())
    choose_many(net,roots,cache)
    active=[]
    for j,(env,v,(k,kind,alt)) in enumerate(zip(envs,roots,points,strict=True)):
        assert cache[v]==int(record["commands"][k]) and alt==INVERSE[cache[v]]
        if not env.step(alt)[1]: active.append(j)
    while active:
        views=[envs[j].view() for j in active]
        choose_many(net,views,cache)
        active=[j for j,v in zip(active,views,strict=True) if not envs[j].step(cache[v])[1]]
    out=[]
    for env,(k,kind,alt) in zip(envs,points,strict=True):
        r=env.record()
        assert r["commands"].startswith(record["commands"][:k]+str(alt))
        label="reverse" if r["success"] and not record["success"] else "straight" if record["success"] and not r["success"] else "tie"
        out.append(dict(step=k,kind=kind,straight=int(record["commands"][k]),reverse=alt,label=label,ride=r))
    return out


def main():
    torch.set_num_threads(1)
    tasks=read(FOLDER/"train.json")["native"]
    frozen=read(BANK/"result.json")
    weights=PARENT/"weights.pt"
    spec=dict(code=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),greedy=digest(BANK/"result.json"),actor=digest(weights),
              design="All 960 original train maps. On the recorded native greedy tape identify first occurrences of entire public views where the prior physical move succeeded and the donor repeats that same direction. Uniformly sample up to four positions within each observable category per map: repeated direction blocked, two legal exits with straight open, or junction with straight open. At every selected prefix physically execute the reverse, then the same unchanged greedy actor until native termination. Matched straight result is the archived actual full greedy ride; verify state, action and all original commands. Neither stocks, future outcome, solver, dev/held nor prior irreversible-error timestamps choose prefixes. A rescue or harm requires an actual finish difference. Use a new training comparison only if one-step reversal rescues at least 30 distinct native training maps spanning at least five families and loses at least 30 distinct maps when straight was correct. Preserve all ties and raw alternate tapes.")
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    totals=Counter()
    families=defaultdict(Counter)
    labels=defaultdict(list)
    for row in tasks:
        if (HERE/"verified-target.json").exists(): return
        tid=row["task_id"]
        source=BANK/"cases"/(tid+".json")
        assert digest(source)==frozen["labels"][tid]["tape"]
        baseline=read(source)["greedy"]
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            pts=select(row,baseline)
            course.register(path,dict(task=tid,baseline=digest(source),forks=forks(net,row,baseline,pts)))
        case=read(path)
        assert case["task"]==tid and case["baseline"]==digest(source)
        rows=case["forks"]
        count=Counter(r["label"] for r in rows)
        for key in ("reverse","straight"):
            if count[key]: labels[key].append(tid)
        for target in (totals,families[row["family"]]):
            target.update(maps=1,selected=len(rows),baseline_wins=baseline["success"],**count)
            target.update(reverse_maps=count["reverse"]>0,straight_maps=count["straight"]>0,
                          alternative_steps=sum(r["ride"]["steps"] for r in rows))
    support=sum(bool(v["reverse_maps"]) for v in families.values())
    gate=len(labels["reverse"])>=30 and support>=5 and len(labels["straight"])>=30
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,by_family=families,
                    parents=labels,rescue_families=support,eligible=gate))
    print("Observable native reversals",totals,"families",support,"eligible",gate,flush=True)


if __name__=="__main__":
    main()
