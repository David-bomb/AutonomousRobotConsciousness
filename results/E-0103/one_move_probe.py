"""На неудачных исходных учебных стартах проверить цену одного решения замороженного GRPO."""
from collections import Counter
from pathlib import Path
import torch

from frontier_data import FOLDER
from parent_tasks import OUT as PARENTS
from protocol import HERE, SEED, course, digest, read
from policy_impl import Navigator, batch, encode

OUT=HERE/"one-move-probe"


def points(row,original):
    env=course.CourseRide(row)
    seen=set()
    triggers={"start":0}
    for i,action in enumerate(original["commands"]):
        view=env.view()
        if view.moved is False:
            triggers.setdefault("after_bump",i)
        if view in seen:
            triggers.setdefault("repeated_view",i)
        seen.add(view)
        env.step(int(action))
    assert env.record()==original
    return triggers


def counterfactuals(net,row,commands,step,cache):
    envs=[course.CourseRide(row) for _ in range(8)]
    active=[]
    for action,env in enumerate(envs):
        for used in commands[:step]:
            assert not env.step(int(used))[1]
        if not env.step(action)[1]:
            active.append(action)
    while active:
        views=[envs[i].view() for i in active]
        fresh=list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            scores=net(*batch([encode(v) for v in fresh],"cpu"))
            cache.update(zip(fresh,scores.argmax(1).tolist(),strict=True))
        active=[i for i,v in zip(active,views,strict=True) if not envs[i].step(cache[v])[1]]
    return [e.record() for e in envs]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    baseline=HERE/"baselines"/f"grpo-{SEED}"
    tape=baseline/"parent-train/rides.json"
    weights=baseline/"weights.pt"
    originals={r["name"]:r for r in read(tape)}
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    selected=read(PARENTS/"tasks.json")["selected"]
    ids=[p["tasks"][-1] for group in selected.values() for p in group if not originals[rows[p["tasks"][-1]]["name"]]["success"]]
    assert len(set(ids))==len(ids)==94 and all("train" in rows[t]["name"] for t in ids)
    course.register(OUT/"registration.json",dict(train=digest(FOLDER/"train.json"),selection=digest(PARENTS/"tasks.json"),
                    tape=digest(tape),weights=digest(weights),ids=ids,script=digest(Path(__file__)),
                    triggers=["start","after_bump","repeated_view"],actions=8,
                    definition="One intervening command. Frozen greedy policy before and after, native blind simulator, original resources. Training-only diagnostic.",
                    decision="If at least 24 of 94 failures can finish after one intervention, test group-relative advantage for a single decision on training starts. Otherwise examine longer decision sequences."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    totals=Counter()
    by_trigger={}
    by_family={}
    for tid in ids:
        row=rows[tid]
        original=originals[row["name"]]
        name=row["name"]
        file=OUT/"records"/(tid+".json")
        if not file.exists():
            triggers=points(row,original)
            cache={}
            by_index={str(i):counterfactuals(net,row,original["commands"],i,cache) for i in sorted(set(triggers.values()))}
            for when,records in by_index.items():
                i=int(when)
                assert records[int(original["commands"][i])]==original
                assert all(r["commands"][:i]==original["commands"][:i] and int(r["commands"][i])==a for a,r in enumerate(records))
            course.register(file,dict(task=tid,name=name,triggers=triggers,indices=by_index))
        record=read(file)
        solved=False
        for trigger,i in record["triggers"].items():
            records=record["indices"][str(i)]
            reachable=any(r["success"] for r in records)
            by_trigger.setdefault(trigger,Counter()).update(evaluated=1,solvable=int(reachable))
            solved|=reachable
        by_family.setdefault(row["family"],Counter()).update(evaluated=1,solvable=int(solved))
        totals.update(evaluated=1,solvable=int(solved),
                      rides=sum(map(len,record["indices"].values())),
                      commands=sum(r["steps"] for records in record["indices"].values() for r in records))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,by_trigger=by_trigger,
                    by_family=by_family,gate=totals["solvable"]>=24))
    print(dict(totals),by_trigger,flush=True)


if __name__=="__main__":
    main()
