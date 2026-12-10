"""Подбор глубины обязательной станции по жадной проверке на учебных картах."""
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

# CourseDeck also resolves the sampler class in the original __main__ checkpoints.
from course import (HERE, CourseDeck, CourseRide, assess_rows, bank, digest, evaluate, learner_for,
                    locate, read, register, save, train, trainer)
from maze.interface import Move
from service_course import task


def through_station(parent):
    row=task(parent,1)
    if row is None:
        return None
    symbol=row["required"]
    grid=row["grid"]
    x,y=locate(grid,"A")
    sx,sy=locate(grid,symbol)
    dx,dy=sx-x,sy-y
    assert abs(dx)+abs(dy)==1
    gx,gy=sx+dx,sy+dy
    if not (0<=gy<len(grid) and 0<=gx<len(grid[0]) and grid[gy][gx]=="."):
        return None
    cells=[list(s.replace("B",".")) for s in grid]
    cells[gy][gx]="B"
    row=dict(row,name=parent["name"]+"-service-through",grid=["".join(s) for s in cells],shortest=2)
    ride=CourseRide(row)
    command=tuple(Move).index(Move((dx,dy)))
    assert not ride.step(command)[1]
    assert ride.step(command)[1] and ride.record()["qualified"]
    return row


def balanced(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["required"]].append(r)
    return [r for pair in zip_longest(*(groups[k] for k in sorted(groups))) for r in pair if r]


def main():
    root=HERE/"q-service-adaptive"
    if (root/"result.json").exists():
        return
    parents=[read(HERE/f"q-mixed-{lr}"/"result.json") for lr in ("normal","low")]
    chosen=min(parents,key=lambda r:(-r["score"],r["collisions"]))
    source=(HERE/chosen["weights"]).parent
    register(root/"config.json",dict(method="q",code=digest(Path(__file__)),parent=chosen["weights"],
        hash=chosen["sha256"],lr=.00006,teaching_epsilon=.35,original_epsilon=.15,
        limits=[32,80,160,340],teaching_blocks=8,gate="at least 75% qualified in each required-service group on train",
        reason="REINFORCE success on generated mandatory tasks: 54/283 then 18/1157 then 0/1237"))
    all_maps=bank("train")
    service=[r for r in all_maps if r["stage"] in (4,5)]
    lessons=[]
    for depth in range(4):
        parents=[r for r in service if depth==3 or r["stage"]==4]
        generated=[through_station(r) if depth==0 else task(r,depth) for r in parents]
        bank_rows=balanced([r for r in generated if r is not None])
        assert len(bank_rows)>=32 and {"F","R"}<={r["required"] for r in bank_rows}
        lessons.append(bank_rows)
    learner=learner_for("q",.00006)
    trainer.restore(source/"state.pt.gz",learner)
    for group in learner.optim.param_groups:
        group["lr"]=.00006
    learner.cfg["epsilon"]=[.35,.35]
    weak={}
    previous=[r for r in all_maps if r["stage"]==2][:32]
    depth=attempt=0
    for step in range(1,9):
        count=(32,80,160,340)[min(3,attempt//2)]
        current=lessons[depth][:count]
        folder=root/f"b{step:03}"
        register(folder/"current-maps.json",current)
        weak=train(learner,current,previous,[],weak,folder,1019950+step,"q")
        # These are training rows. No held-out outcome sets the difficulty.
        probe=current[:8*len({r["required"] for r in current})]
        evaluate(learner.net,probe,folder/"train-probe",folder/"weights.pt")
        outcomes=read(folder/"train-probe/rides.json")
        needs={r["name"]:r["required"] for r in probe}
        groups=defaultdict(list)
        for r in outcomes:
            groups[needs[r["name"]]].append(r["qualified"])
        passed=all(4*sum(draws)>=3*len(draws) for draws in groups.values())
        save(folder/"verdict.json",dict(depth=depth,maps=len(current),qualified={k:[sum(v),len(v)] for k,v in groups.items()},passed=passed))
        if passed:
            previous=current[:64]
            depth+=1
            attempt=0
            if depth==4:
                break
        else:
            attempt+=1
    folder=root/f"b{step+1:03}"
    learner.cfg["epsilon"]=[.15,.15]
    register(folder/"current-maps.json",all_maps)
    weak=train(learner,all_maps,previous,current,weak,folder,1019960,"q")
    weights=folder/"weights.pt"
    for s in (4,5):
        evaluate(learner.net,[r for r in bank("stage") if r["stage"]==s],folder/f"skill-{s}",weights)
    dev=evaluate(learner.net,assess_rows("dev"),root/"dev",weights)
    save(root/"result.json",dict(eligible=True,score=dev["successes"],collisions=dev["bump_rate"],
        blocks=step+1,weights=weights.relative_to(HERE).as_posix(),sha256=digest(weights)))


if __name__=="__main__":
    main()
