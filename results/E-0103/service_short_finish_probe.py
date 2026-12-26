"""Промежуточный финиш только на исходных учебных геометриях. Оценка замороженного донора."""
from collections import Counter
from pathlib import Path
import torch

from service_skills_maps import OUT,ROOT,TYPES,read,digest,freeze,identity,cardinal
from service_skills_verify import check_row
from retry_candidates import rides
from train_policy_drift import network
from protocol import SEED,course
from maze.grid import wave

DIR=OUT/"short-finish"
PILOT=ROOT/read(ROOT/"service-stage/design.json")["donors"]["side39"]
SEEDS=(10312130,10312131,10312132)


def shorten(x,witness):
    route=course.CourseRide(x)
    a=route.env.position
    stations=[]
    chain=[a]
    for i,c in enumerate(witness,1):
        route.step(int(c))
        p=route.env.position
        chain.append(p)
        if x["grid"][p[1]][p[0]] in "FR": stations.append(i)
    assert stations and route.record()["success"] and route.record()["services"]==x["required"]
    s=chain[stations[0]]
    dist={q:d for q,d,_ in wave(tuple(x["grid"]),[a])}
    excess=len(witness)-x["shortest"]
    horizon=max(x["fuel"] if "F" in x["required"] else 0,2*x["health"] if "R" in x["required"] else 0)
    for t in range(stations[-1]+1,len(witness)):
        b=chain[t]
        if b in chain[:t] or cardinal(a,b)!=x["heading"] or dist[b]<=horizon or t-dist[b]!=excess: continue
        cross=(b[0]-a[0])*(s[1]-a[1])-(b[1]-a[1])*(s[0]-a[0])
        if cross==0 or (cross>0)!=bool(x["side"]): continue
        grid=[list(line.replace("B",".")) for line in x["grid"]]
        assert grid[b[1]][b[0]]=="."
        grid[b[1]][b[0]]="B"
        grid=["".join(line) for line in grid]
        if any(d<=dist[b] and grid[q[1]][q[0]] in "FR" and dist[q]+d==dist[b] for q,d,_ in wave(tuple(grid),[b])):
            continue
        y=dict(x,grid=grid,name=x["name"]+"-short",shortest=dist[b],feasible_length=t)
        y["task_id"]=identity(y)
        return y,witness[:t]
    return x,witness


def build():
    reg=read(OUT/"registration.json")
    assert digest(OUT/"registration.json")==read(OUT/"admission.json")["registration"]
    assert all(digest(ROOT/file)==value for file,value in reg["files"].items())
    assert digest(PILOT/"weights.pt")==reg["donors"]["side39"]["sha"]
    assert digest(OUT/"witnesses.json")==read(OUT/"checks.json")["files"]["witnesses.json"]
    witness=read(OUT/"witnesses.json")
    freeze(DIR/"probe-registration.json",dict(code=digest(Path(__file__)),protocol=digest(OUT/"registration.json"),
        witnesses=digest(OUT/"witnesses.json"),seeds=SEEDS,weights=digest(PILOT/"weights.pt"),
        diagnostic="Only 200 first-band mandatory train pairs. Greedy then one group of four sampled at T=.25 per task and seed. Independent stream per map. Equal starting seeds per pair.",
        rule="Change B only. Shortest feasible certified prefix with the same excess, heading, side, service order and forced stations. Keep all other cases. Do not select individual cases by results. Require nonnegative changes in groups with varied reward at every seed, mean >= 5 extra per 200."))
    pairs={}
    seen={}
    stats={}
    for kind in TYPES[:-1]:
        cnt=Counter()
        for x in read(OUT/"train.json")[kind]:
            if x["band"]!=1: continue
            tid=x["task_id"]
            cert=witness[tid]
            old=check_row(x,kind,cert,seen)
            y,prefix=shorten(x,cert)
            new=check_row(y,kind,prefix,seen)
            assert old["services"]==new["services"] and old["excess"]==new["excess"]
            assert old["reversed_edges"]==new["reversed_edges"] and old["geometry"]==new["geometry"]
            assert [v.replace("B",".") for v in x["grid"]]==[v.replace("B",".") for v in y["grid"]]
            diff=len(cert)-len(prefix)
            assert diff>=0
            cnt.update(n=1,changed=int(diff>0),original=len(cert),short=len(prefix),delta=diff)
            pairs[tid]=dict(original=x,short=y)
        stats[kind]=cnt
    assert len(pairs)==len({v["short"]["geometry"] for v in pairs.values()})==200
    freeze(DIR/"pairs.json",pairs)
    freeze(DIR/"pairs-check.json",dict(pairs=digest(DIR/"pairs.json"),summary=stats))
    print(stats,flush=True)
    return list(pairs.values())


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    pairs=build()
    net=network(PILOT/"weights.pt")
    records={}
    result={}
    for mode in ("original","short"):
        stats={"greedy":Counter(),**{str(seed):Counter() for seed in SEEDS}}
        for i,pair in enumerate(pairs):
            path=DIR/mode/(str(i)+".json")
            x=pair[mode]
            if not path.exists():
                t=rides(net,[x],0.,SEED)[0]
                groups={str(seed):rides(net,[x]*4,.25,seed+100*i) for seed in SEEDS}
                freeze(path,dict(greedy=t,sampled=groups))
            raw=read(path)
            records[path.relative_to(DIR).as_posix()]=digest(path)
            t=raw["greedy"]
            assert t["name"]==x["name"]
            stats["greedy"].update(maps=1,success=t["success"],qualified=int(t["success"] and t["services"]==x["required"]),
                                any_bump=int(t["bumps"]>0),commands=t["steps"])
            for seed,g in raw["sampled"].items():
                assert len(g)==4 and all(z["name"]==x["name"] for z in g)
                wins=sum(z["success"] for z in g)
                stats[seed].update(groups=1,commands=sum(z["steps"] for z in g),wins=wins,
                    winning_groups=int(wins>0),variable=int(len(set(z["actual_return"] for z in g))>1))
        result[mode]=stats
        print(mode,stats,flush=True)
    delta=[result["short"][str(seed)]["variable"]-result["original"][str(seed)]["variable"] for seed in SEEDS]
    ok=min(delta)>=0 and sum(delta)>=5*len(delta)
    freeze(DIR/"probe.json",dict(results=result,files=records,eligible=ok,delta=delta,check=digest(DIR/"pairs-check.json"),
                                protocol=digest(DIR/"probe-registration.json")))
    print("Eligible",ok,delta,flush=True)


if __name__=="__main__":
    main()
