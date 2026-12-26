"""Проверить, какие части удачной учебной ленты возвращаются к точно тому же открытому наблюдению."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from expanded_elite_data import OUT as BANK, EXPLORATION
from frontier_data import FOLDER
from native_success_inventory import OUT as ARCHIVE
from protocol import HERE, course, digest, read

OUT=HERE/"trace-loops"


def verify(row,raw):
    env=course.CourseRide(row)
    tape=raw["commands"]
    views=[]
    last={}
    for i,cmd in enumerate(tape):
        v=env.view()
        views.append(v)
        last[v]=i
        assert env.step(int(cmd))[1]==(i+1==len(tape))
    actual=env.record()
    assert all(raw[k]==v for k,v in actual.items()) and actual["status"]=="SUCCESS"
    keep=[]
    j=0
    while j<len(tape):
        k=last[views[j]]
        assert k>=j
        keep.append(k)
        j=k+1
    assert keep[-1]==len(tape)-1 and len({views[k] for k in keep})==len(keep)
    altered=course.CourseRide(row)
    failure=None
    for p,k in enumerate(keep):
        if altered.view()!=views[k]:
            failure="different native blind view"
            break
        _,end=altered.step(int(tape[k]))
        if end!=(p+1==len(keep)):
            failure="different native termination"
            break
    result=altered.record() if failure is None else None
    if result is not None and not result["success"]:
        failure="native terminal loss"
    if failure is not None:
        result=None
    else:
        assert result["steps"]==len(keep) and result["commands"]=="".join(tape[k] for k in keep)
        assert result["actual_return"]+1e-12>=actual["actual_return"]
    return dict(raw=actual,indices=keep,verified=result,rejection=failure)


def main():
    original=read(ARCHIVE/"success-inventory.json")["best"]
    extra=read(EXPLORATION/"expansion-result.json")["new_native_wins"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    order=read(BANK/"banks.json")
    ids=order["old"]+order["added"]
    assert len(set(ids))==573 and set(original).isdisjoint(extra)
    course.register(OUT/"registration.json",dict(train=digest(FOLDER/"train.json"),original=digest(ARCHIVE/"success-inventory.json"),
       extra=digest(EXPLORATION/"expansion-result.json"),ids=ids,script=digest(Path(__file__)),
       method="For each actually successful native training tape index the LAST occurrence of each identical entire public BlindView. Walk forward over original indices and take that recorded exit action. The proposed tape is a strict subsequence. Physically replay from native A and accept only when every before-action view equals the source BlindView and the terminal is a genuine success. Fall back to the original for any discrepancy. No search over actions, shortest-route labels or hidden stocks.",
       gate="Consider a controlled same-573-map retraining only if at least 25 training tapes become strictly shorter verified successes and the chosen bank retains all 573 physical successes."))
    counts=defaultdict(Counter)
    lens=defaultdict(list)
    ratios=defaultdict(list)
    for tid in ids:
        if (HERE/"verified-target.json").exists():
            return
        label="original428" if tid in original else "added145"
        raw=original[tid] if tid in original else extra[tid]["native"]
        row=tasks[tid]
        assert "train" in row["name"] and row["name"]==raw["name"]
        file=OUT/"cases"/(tid+".json")
        if not file.exists():
            course.register(file,verify(row,raw))
        d=read(file)
        assert d["raw"]["commands"]==raw["commands"]
        accepted=d["verified"] is not None
        chosen=d["verified"] if accepted else d["raw"]
        assert chosen["success"]
        for key in ("all",label):
            c=counts[key]
            c.update(maps=1,raw_steps=raw["steps"],raw_bumps=raw["bumps"],selected_steps=chosen["steps"],
                     selected_bumps=chosen["bumps"],shorter=int(chosen["steps"]<raw["steps"]),rejected=int(not accepted),
                     selected_wins=int(chosen["success"]),raw_at_feasible_length=int(raw["steps"]==raw["shortest"]),
                     selected_at_feasible_length=int(chosen["steps"]==chosen["shortest"]))
            lens[key].append(raw["steps"])
            ratios[key].append(raw["steps"]/raw["shortest"])
    result=dict(registration=digest(OUT/"registration.json"),counts=counts,median_raw_length={k:median(v) for k,v in lens.items()},
                median_raw_ratio={k:median(v) for k,v in ratios.items()},gate=counts["all"]["shorter"]>=25 and counts["all"]["selected_wins"]==573)
    course.register(OUT/"result.json",result)
    print(result["counts"],"median ratios",result["median_raw_ratio"],"gate",result["gate"],flush=True)


if __name__=="__main__":
    main()
