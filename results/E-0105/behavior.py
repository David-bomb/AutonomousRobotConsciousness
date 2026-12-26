"""Compare archived trajectories and the strict pair without re-running a policy."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import sys

from cuda_profile import HERE, ORIGINAL, PAIRED, guard

sys.addaudithook(guard)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def block(folder, number):
    rows = lines(folder/"train.jsonl")
    stages = read(folder/"stage/rides.json")
    if number>5:
        stages = [r for r in stages if r["stage"]==6]
    groups = defaultdict(list)
    for r in rows:
        groups[r["grpo_group"]].append(r["actual_return"])
    assert all(len(group)==4 for group in groups.values())
    return dict(block=number,episodes=len(rows),groups=len(groups),wins=sum(r["success"] for r in rows),
                informative=sum(len(set(g))>1 for g in groups.values()),
                reward=sum(r["actual_return"] for r in rows)/len(rows),
                stage_n=len(stages),stage_wins=sum(r["success"] for r in stages),
                stage_starts=dict(Counter(r["commands"][0] for r in stages)))


def analyze(roots, targets):
    root, tail = roots
    stages = [block((root if i<=6 else tail)/f"b{i:02}",i) for i in range(1,13)]
    records = read(tail/"dev/rides.json")
    assert len(records)==len(targets)==100 and {r["name"] for r in records}==set(targets)
    wins = [r["name"] for r in records if r["success"]]
    result = dict(blocks=stages,dev_wins=len(wins),finished=sorted(wins),
                  commands=dict(Counter("".join(r["commands"] for r in records))),
                  starts=dict(Counter(r["commands"][0] for r in records)),
                  attempted_up=sum(any(a in "047" for a in r["commands"]) for r in records))
    result["by_vertical_direction"] = {direction:dict(
        total=list(targets.values()).count(direction),
        won=sum(targets[name]==direction for name in wins)) for direction in sorted(set(targets.values()))}
    result["last_seven"] = {key:sum(b[key] for b in stages[5:]) for key in ("groups","informative","episodes","wins")}
    return result


def height(grid,symbol):
    return next(y for y,row in enumerate(grid) if symbol in row)


def main():
    if not __debug__:
        raise ValueError("Check requires assertions")
    dev = HERE.parent/"E-0018/data/dev.jsonl"
    assert sha256(dev.read_bytes()).hexdigest()==read(HERE/"registration.json")["sources"]["results/E-0018/data/dev.jsonl"]
    targets = {}
    for row in lines(dev):
        delta = height(row["grid"],"B")-height(row["grid"],"A")
        targets[row["name"]] = "above" if delta<0 else "below" if delta>0 else "same_row"
    roots = {"E102":(ORIGINAL/"scratch",)*2, "E104":(PAIRED/"common",PAIRED/"frozen")}
    if (HERE/"verified.json").exists():
        roots["E105"] = (HERE/"A/scratch",)*2
    for name,pair in roots.items():
        data = analyze(pair,targets)
        dest = HERE/f"behavior-{name}.json"
        if dest.exists():
            assert data==read(dest)
        else:
            with dest.open("x", encoding="utf-8") as file:
                json.dump(data,file,indent=2)
        print(name,data["commands"],data["by_vertical_direction"],data["last_seven"])


if __name__=="__main__":
    main()
