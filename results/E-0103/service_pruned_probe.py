"""Временные промежуточные учебные карты. Удаляем незанятые концы тупиков."""
from collections import Counter
from pathlib import Path
import torch

from service_skills_maps import OUT,ROOT,TYPES,read,digest,freeze,graph,identity,shape,reserved
from service_skills_verify import check_row
from retry_candidates import rides
from train_policy_drift import network
from protocol import SEED,course

DIR=OUT/"pruned"
PILOT=ROOT/read(ROOT/"service-stage/design.json")["donors"]["side39"]


def prune(grid):
    edges=graph(grid)
    # Удаляем по одному слою листьев. Условие запрещает убрать опорную клетку диагонального перехода.
    a=list(map(list,grid))
    while True:
        leaves=[(x,y) for (x,y),dest in edges.items() if len(dest)==1 and a[y][x]=="."]
        if not leaves: break
        for x,y in leaves:
            a[y][x]="#"
        edges=graph(a)
    return ["".join(s) for s in a]


def complexity(x,tape):
    ride=course.CourseRide(x)
    edges=graph(x["grid"])
    total=sum(len(adj)>=3 for adj in edges.values())
    path=0
    for cmd in tape:
        path+=int(len(edges[ride.env.position])>=3)
        ride.step(int(cmd))
    assert ride.record()["success"]
    return dict(cells=len(edges),forks=total,on_path=path)


def verify(x,y):
    # Проверить все физические переходы между сохранившимися клетками и все публичные расстояния.
    src=graph(x["grid"])
    dst=graph(y["grid"])
    assert dst.keys() < src.keys() and all(set(edges)==(set(src[k])&dst.keys()) for k,edges in dst.items())
    a=course.CourseRide(x)
    b=course.CourseRide(y)
    assert a.shortest==b.shortest
    for s in "FR":
        assert all(a.env._lengths[s][k]==b.env._lengths[s][k] for k in dst)
    assert all(c==d or (c=="." and d=="#") for left,right in zip(x["grid"],y["grid"],strict=True)
               for c,d in zip(left,right,strict=True))
    assert x["fuel"]==y["fuel"] and x["health"]==y["health"] and x["required"]==y["required"]


def build():
    reg=read(OUT/"registration.json")
    assert digest(OUT/"registration.json")==read(OUT/"admission.json")["registration"]
    assert all(digest(ROOT/file)==value for file,value in reg["files"].items())
    assert digest(PILOT/"weights.pt")==reg["donors"]["side39"]["sha"]
    assert digest(OUT/"witnesses.json")==read(OUT/"checks.json")["files"]["witnesses.json"]
    witness=read(OUT/"witnesses.json")
    known,sources=reserved()
    for path in ("train.json","validation.json"):
        for group in read(OUT/path).values():
            for x in group: known.add(x["geometry"])
    freeze(DIR/"probe-registration.json",dict(code=digest(Path(__file__)),protocol=digest(OUT/"registration.json"),
        known=sources,witnesses=digest(OUT/"witnesses.json"),seed=SEED,weights=digest(PILOT/"weights.pt"),
        diagnostic="Only 250 first-band train pairs. Greedy then one group of four sampled at T=.25 per row, unchanged actor.",
        rule="Remove only unoccupied terminal spurs, retain originals on collision. Fewer mandatory route forks and no reduction in mandatory groups with a finish required to admit."))
    paired={}
    summary=Counter()
    seen={}
    for kind,group in read(OUT/"train.json").items():
        for x in group:
            if x["band"]!=1: continue
            tid=x["task_id"]
            s="required" if x["required"] else "skip"
            cert=witness[tid]
            check_row(x,kind,cert,seen)
            grid=prune(x["grid"])
            geometry=shape(grid)
            y=x
            if geometry not in known:
                y=dict(x,grid=grid,geometry=geometry,name=x["name"]+"-pruned")
                y["task_id"]=identity(y)
                verify(x,y)
                check_row(y,kind,cert,seen)
                known.add(geometry)
                summary[s+"_changed"]+=1
            for row,mode in ((x,"original"),(y,"pruned")):
                for k,v in complexity(row,cert).items():
                    summary[s+"_"+mode+"_"+k]+=v
            paired[tid]=dict(original=x,pruned=y)
    assert len(paired)==250 and len({v["pruned"]["geometry"] for v in paired.values()})==250
    freeze(DIR/"paired.json",paired)
    freeze(DIR/"pairs-check.json",dict(pairs=digest(DIR/"paired.json"),summary=summary))
    print(summary,flush=True)
    return paired,summary


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    pairs,summary=build()
    net=network(PILOT/"weights.pt")
    records={}
    result={}
    for mode in ("original","pruned"):
        stats=dict(skip=Counter(),required=Counter())
        rows=[x[mode] for x in pairs.values()]
        for start in range(0,len(rows),10):
            batch=rows[start:start+10]
            greedy=rides(net,batch,0.,SEED)
            groups=rides(net,[x for x in batch for _ in range(4)],.25,SEED+start)
            path=DIR/mode/(str(start)+".json")
            freeze(path,dict(greedy=greedy,sampled=groups))
            records[path.relative_to(DIR).as_posix()]=digest(path)
            for i,(x,t) in enumerate(zip(batch,greedy,strict=True)):
                g=groups[i*4:i*4+4]
                assert x["name"]==t["name"] and all(z["name"]==x["name"] for z in g)
                wins=sum(z["success"] for z in g)
                stat=stats["required" if x["required"] else "skip"]
                stat.update(maps=1,greedy=t["success"],qualified=int(t["success"] and t["services"]==x["required"]),
                    any_bump=int(t["bumps"]>0),greedy_commands=t["steps"],sampled_commands=sum(z["steps"] for z in g),
                    sampled_wins=wins,winning_groups=int(wins>0),variable=int(len(set(z["actual_return"] for z in g))>1))
        result[mode]=stats
        print(mode,stats,flush=True)
    ok=(summary["required_pruned_on_path"]<summary["required_original_on_path"] and
        result["pruned"]["required"]["winning_groups"]>=result["original"]["required"]["winning_groups"])
    freeze(DIR/"probe.json",dict(results=result,files=records,eligible=ok,check=digest(DIR/"pairs-check.json"),
                                protocol=digest(DIR/"probe-registration.json")))
    print("Eligible",ok,flush=True)


if __name__=="__main__":
    main()
