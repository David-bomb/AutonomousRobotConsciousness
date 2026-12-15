"""Учебные задачи на десяти семействах: ближний старт, обслуживание, исходный лабиринт."""
import random
import sys
from collections import Counter
from pathlib import Path
from course import (HERE,ROOT,CourseDeck,assess_rows,bank,digest,enriched,evaluate,learner_for,
                    lines,locate,read,register,save,short_map,train,trainer,wave)


def service_example(row, symbol, seed):
    rng=random.Random(f"{seed}/{row['name']}/{symbol}")
    grid=tuple(row["grid"])
    sites=[(x,y) for y,line in enumerate(grid) for x,ch in enumerate(line) if ch==symbol]
    rng.shuffle(sites)
    for site in sites[:4]:
        distances={p:d for p,d,_ in wave(grid,[site]) if d<=5}
        starts=[p for p,d in distances.items() if 1<=d<=3 and grid[p[1]][p[0]]=="."]
        rng.shuffle(starts)
        for a in starts[:4]:
            resource=distances[a] if symbol=="F" else (distances[a]+1)//2
            deadline=resource if symbol=="F" else 2*resource
            from_start={p:d for p,d,_ in wave(grid,[a]) if d<=9}
            ends=[p for p,d in distances.items() if 2<=d<=5 and from_start.get(p,0)>deadline and grid[p[1]][p[0]]=="."]
            if not ends:
                continue
            b=rng.choice(ends)
            cells=[list(s.replace("A",".").replace("B",".")) for s in grid]
            cells[a[1]][a[0]],cells[b[1]][b[0]]="A","B"
            return dict(row,name=f"{row['name']}-local-{symbol}",parent=row["name"],stage=6,
                grid=["".join(line) for line in cells],shortest=from_start[b],target_service=symbol,
                fuel=resource if symbol=="F" else 100,health=resource if symbol=="R" else 100)
    return None


def collect_bank():
    sys.path.insert(0,str(ROOT/"results/E-0018/audit"))
    from audit_splits import shape
    src=ROOT/"results/E-0093/data/train.jsonl"
    expected=read(ROOT/"results/E-0095/data/manifest.json")["inputs"]
    assert digest(src)==expected[str(src.relative_to(ROOT))]
    dev=assess_rows("dev")
    banned={shape(r["grid"]) for r in dev+bank("stage")}
    raw=lines(src)
    assert all("train" in r["name"] and shape(r["grid"]) not in banned for r in raw)
    families=sorted({r["family"] for r in raw})
    groups=[[enriched(dict(r,stage=6,group=i,geometry=shape(r["grid"]))) for r in raw if r["family"]==family]
            for i,family in enumerate(families)]
    assert len(groups)==10 and {len(g) for g in groups}=={100}
    return [r for cycle in zip(*groups) for r in cycle]


def main(method,corrected=False):
    suffix="-feasible" if corrected else ""
    root=HERE/(f"{method}-families"+suffix)
    if (root/"result.json").exists():
        return
    choices=[read(HERE/(f"{method}-mixed-{rate}"+suffix)/"result.json") for rate in ("normal","low")]
    parent=min(choices,key=lambda r:(-r["score"],r["collisions"]))
    source=HERE/parent["weights"]
    feasible = method != "sarsa" or corrected
    register(root/"config.json",dict(parent=parent["weights"],hash=digest(source),
        source=digest(Path(__file__)),lr=.0001,method=method,full_maps=1000,
        schedule=["100 short 3", "200 short 7 and 200 local service", "500 short 14 and original review",
                  "1000 original and targeted subproblems"],budget_per_block=8192,
        short_start_resources="raise-to-distance" if feasible else "inherit",
        source_bank=digest(ROOT/"results/E-0093/data/train.jsonl")))
    learner=learner_for(method,.0001)
    trainer.restore(source.parent/"state.pt.gz",learner)
    for g in learner.optim.param_groups:
        g["lr"]=.0001
    all_maps=collect_bank()
    weak={}
    previous_short=[]
    for i,(n,radius) in enumerate(((100,3),(200,7),(500,14),(1000,20)),1):
        prefix=all_maps[:n]
        seed=101801+i
        nearby=[v for r in prefix if (v:=short_map(r,seed,radius,feasible=feasible))]
        service=[]
        if i in (2,4):
            service=[v for index,row in enumerate(prefix[:200]) if
                     (v:=service_example(row,("F","R")[(index//10+index%10)%2],seed))]
        if i==4:
            current,review,extra=prefix,previous_short,nearby+service
        else:
            current,review,extra=nearby+service,prefix if i>=2 else [],[]
        folder=root/f"b{i:03}"
        register(folder/"current-maps.json",current)
        weak=train(learner,current,review,extra,weak,folder,seed,method)
        weights=folder/"weights.pt"
        stage=evaluate(learner.net,[r for r in bank("stage") if r["stage"]==6],folder/"stage",weights)
        print(method,"family block",i,n,stage["successes"],stage["patterns"],flush=True)
        previous_short=nearby[:100]+service[:100]
    dev=evaluate(learner.net,assess_rows("dev"),root/"dev",weights)
    save(root/"result.json",dict(eligible=True,score=dev["successes"],collisions=dev["bump_rate"],
        blocks=4,weights=weights.relative_to(HERE).as_posix(),sha256=digest(weights)))


if __name__=="__main__":
    corrected=sys.argv[2:]==["feasible"]
    main(sys.argv[1],corrected)
    if sys.argv[1]=="sarsa" and not corrected:
        from detours import main as practice_detours
        practice_detours()
