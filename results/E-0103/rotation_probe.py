"""Симметрии штатной физики и перенос неизменных весов между ориентациями учебных задач."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch
from retry_candidates import BANDS, FOLDER, rides
from protocol import DONORS, HERE, course, digest, read
from policy_impl import Navigator
from maze.interface import Move
from audit_splits import shape

OUT=HERE/"rotation-probe"


def transformed(row,turns,reflected):
    grid=tuple(row["grid"])
    if reflected:
        grid=tuple(line[::-1] for line in grid)
    for _ in range(turns):
        grid=tuple("".join(col) for col in zip(*reversed(grid)))
    return dict(row,name=f"{row['name']}-rotation{turns}-mirror{int(reflected)}",grid=list(grid),parent=row["name"])


def action_map(turns,reflected):
    by_vector={m.value:i for i,m in enumerate(Move)}
    result=[]
    for m in Move:
        x,y=m.value
        if reflected:
            x=-x
        for _ in range(turns):
            x,y=-y,x
        result.append(by_vector[x,y])
    return result


def main():
    torch.set_num_threads(1)
    net=Navigator()
    weights=DONORS["grpo"]
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    net.eval()
    bank=read(FOLDER/"train.json")
    groups={}
    for band in BANDS:
        families=defaultdict(list)
        for row in bank[band]:
            families[row["family"]].append(row)
        groups[band]=[r for f,rows in sorted(families.items())
                      for r in random.Random(f"E103-symmetry/{band}/{f}").sample(rows,2)]
    course.register(OUT/"registration.json",dict(weights=digest(weights),bank=digest(FOLDER/"train.json"),
            script=digest(Path(__file__)),tasks={b:[r["task_id"] for r in v] for b,v in groups.items()}))
    per_band={}
    total=Counter()
    for band,parents in groups.items():
        original=rides(net,parents,0.,1)
        maps={r["name"]:r for r in parents}
        results=defaultdict(list)
        direct_replays=0
        for reflected in (False,True):
            for turns in range(4):
                variants=[transformed(maps[r["name"]],turns,reflected) for r in original]
                transfer=action_map(turns,reflected)
                for record,row in zip(original,variants):
                    assert shape(row["grid"])==maps[record["name"]]["geometry"]
                    env=course.CourseRide(row)
                    for a in record["commands"]:
                        env.step(transfer[int(a)])
                    moved=env.record()
                    assert all(moved[k]==record[k] for k in ("status","steps","success","bumps","shortest","actual_return","refuels","repairs"))
                    direct_replays+=1
                observed=rides(net,variants,0.,1)
                for old,new in zip(original,observed):
                    if not reflected and not turns:
                        assert old["commands"]==new["commands"]
                    results[old["name"]].append(new)
        stats=Counter()
        for name,group in results.items():
            wins=sum(r["success"] for r in group)
            stats["all" if wins==8 else "none" if wins==0 else "mixed"]+=1
            stats["finishes"]+=wins
            stats["rides"]+=len(group)
            stats["original_wins"]+=group[0]["success"]
        stats["rotated_replays"]=direct_replays
        course.register(OUT/(band+".json"),dict(stats=stats,rides=results))
        per_band[band]=stats
        total.update(stats)
        print(band,dict(stats),flush=True)
    course.register(OUT/"summary.json",dict(weights=digest(weights),by_band=per_band,total=total))
    print(total,flush=True)

if __name__=="__main__":
    main()
