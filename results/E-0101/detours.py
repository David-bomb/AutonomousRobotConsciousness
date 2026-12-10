"""Учебные старты перед препятствиями и обслуживание в разных семействах."""
import random
from pathlib import Path
from course import (HERE,CourseDeck,assess_rows,bank,digest,evaluate,learner_for,read,
                    register,save,train,trainer,wave)
import open_stage
from families import collect_bank,service_example
from maze.grid import destination
from maze.interface import Move


def detour(row,radius,seed):
    rng=random.Random(f"{seed}/{row['name']}")
    grid=tuple(line.replace("A",".").replace("B",".") for line in row["grid"])
    cells=[(x,y) for y,line in enumerate(grid) for x,ch in enumerate(line) if ch=="."]
    rng.shuffle(cells)
    fallback=None
    for goal in cells[:32]:
        # The sampler checks only the difficulty of candidate starts. No actions are stored.
        ds={p:d for p,d,_ in wave(grid,[goal]) if d<=radius}
        def direct(p):
            return max(abs(goal[0]-p[0]),abs(goal[1]-p[1]))
        choices=[p for p,d in ds.items() if radius//2<=d<=radius and d>=direct(p)+2
                 and grid[p[1]][p[0]]=="."]
        rng.shuffle(choices)
        if choices and fallback is None:
            fallback=(choices[0],goal,ds[choices[0]])
        for start in choices:
            moves=[n for m in Move if (n:=destination(grid,start,m)) is not None and ds.get(n)==ds[start]-1]
            if moves and all(direct(n)>=direct(start) for n in moves):
                fallback=(start,goal,ds[start])
                break
        else:
            continue
        break
    if fallback is None:
        return None
    (x,y),(gx,gy),length=fallback
    changed=list(map(list,grid))
    changed[y][x],changed[gy][gx]="A","B"
    return dict(row,name=f"{row['name']}-detour{radius}",parent=row["name"],stage=6,
        grid=["".join(line) for line in changed],shortest=length,fuel=100,health=100)


def main():
    root=HERE/"sarsa-local-detours"
    if (root/"result.json").exists():
        return
    source=HERE/"sarsa-retention-low/b002-s2-n32-r1"
    register(root/"config.json",dict(source=digest(source/"weights.pt"),code=digest(Path(__file__)),
        gamma=.97,trace=.85,lr=[.0001,.00005],methods="SARSA, unchanged Navigator",
        reason="weak transfer for gaps/pockets and depleted resources. Increase horizon and expose short obligatory detours",
        budget=8192,full_original_maps=900))
    open_stage.GAMMA=.97
    learner=learner_for("sarsa",.0001)
    trainer.restore(source/"state.pt.gz",learner)
    originals=bank("train")
    val=bank("stage")
    real=collect_bank()
    obstacle=[r for r in originals if r["stage"]==3]
    old=[r for r in originals if r["stage"] in (1,2)][:160]
    weak={}
    previous_local=[]
    for i,radius in enumerate((5,9,15,20),1):
        seed=101920+i
        folder=root/f"b{i:03}"
        for g in learner.optim.param_groups:
            g["lr"]=.0001 if i<=2 else .00005
        local=[v for r in obstacle[:min(160,i*48)]+real[:min(200,i*50)] if (v:=detour(r,radius,seed))]
        service=[dict(v,name=f"{v['name']}-{seed}") for j,r in enumerate(real[:min(200,i*50)]) if
                 (v:=service_example(r,("F","R")[(j//10+j%10)%2],seed))]
        active=local+service if i<=2 else (obstacle+service if i==3 else originals)
        review=old if i<=2 else previous_local
        extra=[] if i<=2 else local+service if i==4 else local
        register(folder/"current-maps.json",active)
        weak=train(learner,active,review,extra,weak,folder,seed,"sarsa")
        previous_local=local+service
        w=folder/"weights.pt"
        checks={}
        for s in (2,3,4,5,6):
            stats=evaluate(learner.net,[r for r in val if r["stage"]==s],folder/f"skill-{s}",w)
            checks[s]=[stats["successes"],stats["qualified"]]
        save(folder/"verdict.json",dict(stage_results=checks))
        print("local-detour",i,checks,flush=True)
    dev=evaluate(learner.net,assess_rows("dev"),root/"dev",w)
    save(root/"result.json",dict(eligible=True,score=dev["successes"],collisions=dev["bump_rate"],
        blocks=4,weights=w.relative_to(HERE).as_posix(),sha256=digest(w)))
