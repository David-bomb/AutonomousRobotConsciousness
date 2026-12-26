"""Прямая проверка информационного интерфейса и физики на разрешённых учебных картах."""
from collections import Counter
import dataclasses
import hashlib
import numpy as np

from protocol import DEV, HERE, course, digest, expected_registration, read, save, source_hashes
from maze.environment import Environment
from maze.interface import Move
from runtime import encode


def check():
    assert source_hashes() == expected_registration()["sources"]
    reg = read(HERE / "registration.json")
    assert reg["source_data"]==digest(HERE/"data-check.json")
    assert reg["queue"]==digest(HERE/"queue.json") and reg["train"]==digest(HERE/"train-pools.json")
    assert read(HERE/"data-check.json")["dev"]==digest(DEV)
    pool=read(HERE/"train-pools.json")
    rows={r["task_id"]:r for group in pool.values() for r in group}
    file=HERE/"runs/grpo-g16-scratch-s95002/groups.jsonl"
    import json
    groups=[]
    hash_prefix=hashlib.sha256()
    with file.open("rb") as stream:
        for line in stream:
            hash_prefix.update(line)
            entry=json.loads(line)
            groups.append(entry)
            if entry["commands"]>=reg["short"]:
                break
    stats=Counter()
    for group in groups:
        selected=[group["rides"][0]]
        winner=next((r for r in group["rides"] if r["success"]),None)
        if winner and winner!=selected[0]:
            selected.append(winner)
        for record in selected:
            replay(group,record,rows,stats)
    assert stats["SUCCESS"] and stats["bumps"]
    fields=[f.name for f in dataclasses.fields(course.CourseRide(next(iter(rows.values()))).view())]
    save(HERE/"physics-audit.json",dict(stats=stats,fields=fields,dev=digest(DEV),trace_prefix=hash_prefix.hexdigest(),
         policy_inputs_equal_with_different_stocks=True,sources_pinned=True))
    print(dict(stats),flush=True)


def replay(group,record,rows,stats):
        row=rows[group["task"]]
        ride=course.CourseRide(row)
        native=Environment(ride.env.level)
        observed=ride.view()
        fields=[f.name for f in dataclasses.fields(observed)]
        assert "fuel" not in fields and "health" not in fields
        assert {"position","dx","dy","memory","window","fuel_distance","repair_distance","last_move","moved"}<=set(fields)
        # Paired starts differing only in latent stocks must encode identically.
        alt=course.CourseRide(dict(row,fuel=1 if row["fuel"]!=1 else 2,health=1 if row["health"]!=1 else 2))
        assert alt.view()==observed and all(np.array_equal(a,b) for a,b in zip(encode(observed),encode(alt.view())))
        for command in record["commands"]:
            idx=int(command)
            native.step(tuple(Move)[idx])
            reward,done=ride.step(idx)
            for attr in ("position","fuel","health","status","refuels","repairs","moved","steps"):
                assert getattr(native,attr)==getattr(ride.env,attr)
            assert done == (native.status.name!="RUNNING")
            if native.status.name=="SUCCESS":
                expected=1-course.previous.excess_penalty(native.steps,ride.shortest)
            else:
                expected=0.
            assert abs(reward-expected)<1e-8
            stats["commands"]+=1
            stats["bumps"]+=not native.moved
        assert ride.record()==record
        stats["rides"]+=1
        stats[native.status.name]+=1


if __name__=="__main__":
    check()
