"""Парное Q-learning по собственным лентам: тот же префикс с исходной или достигнутой целью."""
import random
from pathlib import Path
from course import (HERE,CourseDeck,CourseRide,assess_rows,bank,digest,enriched,evaluate,learner_for,
                    lines,locate,previous,read,register,save,trainer)


def lesson(row, commands, rng):
    env=CourseRide(row)
    seen={}
    original=locate(row["grid"],"A")
    for stop,ch in enumerate(commands[:64],1):
        _,end=env.step(int(ch))
        x,y=env.env.position
        if row["grid"][y][x]=="." and max(abs(x-original[0]),abs(y-original[1]))>=2:
            seen.setdefault((x,y),stop)
        if end:
            break
    if not seen:
        return None
    target=rng.choice(sorted(seen))
    x,y=target
    grid=[list(line.replace("B",".")) for line in row["grid"]]
    grid[y][x]="B"
    moved=dict(row,name=f"{row['name']}-achieved-{x}-{y}",stage=6,
        grid=["".join(line) for line in grid],parent=row["name"])
    moved.pop("shortest")
    return enriched(moved),seen[target],target


def transitions(row,commands):
    ride=CourseRide(row)
    state=trainer.encode(ride.view())
    traj=[]
    for ch in commands:
        a=int(ch)
        reward,done=ride.step(a)
        nxt=trainer.encode(ride.view())
        traj.append((state,a,reward,nxt,done,0,0.,0.))
        state=nxt
    return traj


def main():
    options=[read(HERE/f"q-mixed-{lr}"/"result.json") for lr in ("normal","low")]
    parent=min(options,key=lambda r:(-r["score"],r["collisions"]))
    source=(HERE/parent["weights"]).parent
    base={r["name"]:r for r in bank("train")}
    tape=[r for r in lines(source/"train.jsonl") if r["name"] in base]
    assert {r["name"] for r in tape}==base.keys()
    rng=random.Random(101990)
    rng.shuffle(tape)
    for mode in ("control","achieved"):
        folder=HERE/("q-replay-"+mode)
        if (folder/"result.json").exists():
            continue
        register(folder/"config.json",dict(method="q",schedule="offline-own-trajectories",mode=mode,
             source=parent["weights"],code=digest(Path(__file__)),weights=parent["sha256"],
             tape=digest(source/"train.jsonl"),lr=.00005,batch=48,seed=101990,source_maps=900))
        learner=learner_for("q",.00005)
        trainer.restore(source/"state.pt.gz",learner)
        for g in learner.optim.param_groups:
            g["lr"]=.00005
        before=learner.updates
        pending=[]
        ledger=[]
        supplementary=total=0
        goal_rng=random.Random(101991)
        def fit():
            learner.rng.shuffle(pending)
            for i in range(0,len(pending),48):
                learner.update(pending[i:i+48])
            pending.clear()
        for r in tape:
            row=base[r["name"]]
            seq=r["commands"]
            primary=transitions(row,seq)
            # Old tapes used the geometric reference. Check the original return
            # against its recorded reference, then train on the recomputed rewards.
            recorded=1-previous.excess_penalty(r["steps"],r["shortest"]) if r["success"] else 0.
            assert abs(recorded-r["actual_return"])<1e-8
            assert primary[-1][4] and (primary[-1][2]>0)==bool(r["success"])
            pending.extend(primary)
            total+=len(primary)
            problem=lesson(row,seq,goal_rng)
            entry=dict(name=row["name"],actions=seq,target=None,length=0)
            if problem is not None:
                achieved,stop,xy=problem
                extra=transitions(achieved,seq[:stop]) if mode=="achieved" else primary[:stop]
                if mode=="achieved":
                    assert extra[-1][4] and extra[-1][2]>=.85 and not any(t[4] for t in extra[:-1])
                pending.extend(extra)
                supplementary+=stop
                entry.update(target=xy,length=stop,extra_reward=extra[-1][2],terminal=extra[-1][4])
            ledger.append(entry)
            if len(pending)>=1024:
                fit()
        if pending:
            fit()
        w=folder/"weights.pt"
        trainer.freeze(learner.net,w)
        save(folder/"replay-tapes.json",ledger)
        save(folder/"training.json",dict(original_commands=total,auxiliary_commands=supplementary,
             updates=learner.updates-before,episodes=len(tape),unique_sources=len(base),
             relabelable=sum(x["target"] is not None for x in ledger),auxiliary_wins=sum(x.get("extra_reward",0)>0 for x in ledger)))
        dev=evaluate(learner.net,assess_rows("dev"),folder/"dev",w)
        save(folder/"result.json",dict(eligible=True,score=dev["successes"],collisions=dev["bump_rate"],
            blocks=1,weights=w.relative_to(HERE).as_posix(),sha256=digest(w)))
        print(mode,dev["successes"],len(tape),supplementary,flush=True)


if __name__=="__main__":
    main()
