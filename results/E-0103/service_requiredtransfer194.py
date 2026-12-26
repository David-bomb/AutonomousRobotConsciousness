"""Перенос на учебные карты с обязательным отклонением от кратчайшего пути, фаза 194."""
from pathlib import Path
import json
import sys
from collections import Counter
import torch

from protocol import HERE,course,digest,read,SEED
from service_requiredlesson49 import OUT as RUN,LESSONS,COUNTS,SEEDS,PARENTS,source,G,COLS
from service_radial47 import policy,state
from retry_candidates import rides
from frontier_data import FOLDER

OUT=HERE/"required-transfer194"
DEVINFO=HERE/"service-analysis-20261213/definitions.json"


def register():
    reg=read(RUN/"registration.json")
    assert reg["train"]==digest(FOLDER/"train.json")
    assert reg["driver"]==digest(HERE/"service_requiredlesson49.py")
    assert reg["selection"]==digest(RUN/"selection.json") and reg["orders"]==digest(RUN/"orders.json")
    assert reg["weights"]=={k:digest(f/"weights.pt")for k,f in PARENTS.items()}
    assert read(DEVINFO)["dev"]==read(HERE/"data-check.json")["dev"]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),training=digest(RUN/"registration.json"),
        collect=digest(HERE/"retry_candidates.py"),parents=reg["weights"],train=reg["train"],
        train_reference=reg["previous"],dev_categories=digest(DEVINFO),n=62,device="cpu",
        design="Frozen greedy continuation on all 62 native training parents with feasible route longer than "
        "geometric shortest. Compare by task to the original two networks before learning. Count gains and "
        "losses on re-shown and non-shown parents; non-shown refers only to the current branch. Replay every "
        "saved physical training command to validate sampled outcomes. Dev read only from saved records."))


def verify_tape(row,rec):
    env=course.CourseRide(row)
    assert rec["steps"]==len(rec["commands"]) and rec["reward"]=="log-linear-exp"
    for j,c in enumerate(rec["commands"]):
        assert c in "01234567" and env.step(int(c))[1]==(j+1==rec["steps"])
    assert env.record()==rec


def measure(path,data,weights):
    assert digest(path/"weights.pt")==weights
    net=policy(path/"weights.pt","cpu")
    batch=rides(net,data,0.,SEED)
    assert len(batch)==len(data)==62
    for row,t in zip(data,batch,strict=True):
        assert row["name"]==t["name"] and "train" in t["name"]
        verify_tape(row,t)
    return {row["task_id"]:t for row,t in zip(data,batch,strict=True)}


def controls():
    dataset=read(FOLDER/"train.json")["native"]
    assert len(dataset)==960 and all("train"in v["name"] for v in dataset)
    cases=[v for v in dataset if v["shortest"]<v["feasible_length"]]
    keys={v["task_id"]for v in cases}
    assert len(keys)==len(cases)==62
    before={}
    for k,path in PARENTS.items():
        rows,prior=source(k)
        assert rows==dataset
        before[k]={row["task_id"]:p for row,p in zip(rows,prior,strict=True)if row["task_id"]in keys}
        assert sum(t["success"]for t in before[k].values())=={"minus100":10,"minus50":9}[k]
        origin=OUT/f"{k}.json"
        if not origin.exists():
            course.register(origin,measure(path,cases,read(OUT/"registration.json")["parents"][k]))
        assert read(origin)==before[k]
    return {v["task_id"]:v for v in dataset},cases,before


def sampled(folder,config,bank):
    plan=read(RUN/"orders.json")[str(config["seed"])][config["lesson"]]
    count=config["planned_groups"]
    lines=(folder.parent/"groups.jsonl").read_bytes().splitlines()[:count]
    assert len(lines)==count and count in COUNTS and config["group"]==G==4
    stats=[{"won":Counter(),"miss":Counter()} for _ in range(count//14)]
    seen=set()
    hits=set()
    for i,raw in enumerate(lines):
        group=json.loads(raw)
        task,kind=plan[i]
        assert group["task"]==task and group["kind"]==kind and i+1==group["group"]
        assert len(group["rides"])==G and group["accepted"]
        assert group["wins"]==sum(t["success"]for t in group["rides"])
        seen.add(task)
        if kind=="miss" and group["wins"]:hits.add(task)
        row=bank[task]
        for t in group["rides"]:
            verify_tape(row,t)
            stats[i//14][kind].update(n=1,success=t["success"],bumps=t["bumps"],
                reward=t["actual_return"],commands=t["steps"],visited=bool(t["refuels"]+t["repairs"]))
    assert all(v["n"]==28 for block in stats for v in block.values())
    assert sum(v["commands"]for block in stats for v in block.values())==config["budget"]
    return stats,seen,hits


def point(case,bank,detours,before,devcats):
    seed=case["seed"]
    lesson=case["lesson"]
    parent=case["initial"]
    level=case["planned_groups"]
    assert seed in SEEDS and lesson in LESSONS and parent in PARENTS and level in COUNTS
    name=f'grpo-g4-{case["origin"]}-s{seed}-{RUN.name}'
    folder=HERE/"runs"/name/str(case["budget"])
    summary=read(folder/"summary.json")
    cfg=summary["config"]
    assert cfg["group_plan"]==digest(RUN/"registration.json")
    assert all(cfg[k]==case[k]for k in ("planned_groups","seed","origin","lesson","budget"))
    assert all(summary[k]==case[k] for k in ("weights","dev","commands","updates"))
    assert cfg["source_weights"]==digest(PARENTS[parent]/"weights.pt")
    new=state(folder)
    for k,v in state(PARENTS[parent]).items():
        diff=new[k]!=v
        if k=="head.0.weight":
            assert int(diff.sum())==case["changed"]
            diff[:,COLS]=False
        assert not diff.any()
    stats,seen,hits=sampled(folder,cfg,bank)
    target=OUT/name/f"{level}.json"
    if not target.exists():
        records=measure(folder,detours,case["weights"])
        course.register(target,dict(weights=case["weights"],records=records))
    tape=read(target)
    assert tape["weights"]==case["weights"]==digest(folder/"weights.pt")
    after=tape["records"]
    ref=before[parent]
    assert set(after)==set(ref)
    counts={}
    for k,selected in (("shown",set(after)&seen),("other",set(after)-seen)):
        gained={t for t in selected if after[t]["success"] and not ref[t]["success"]}
        lost={t for t in selected if ref[t]["success"] and not after[t]["success"]}
        counts[k]=dict(n=len(selected),wins=sum(after[t]["success"] for t in selected),gained=len(gained),
            lost=len(lost),changed=sum(after[t]["commands"]!=ref[t]["commands"] for t in selected),
            sampled_and_kept=len(gained&hits))
    dev=read(folder/"dev/rides.json")
    assert len(dev)==100 and {z["name"]for z in dev}==set(devcats)
    assert case["dev"]==sum(z["success"]for z in dev)
    return dict(seed=seed,parent=parent,lesson=lesson,groups=level,counts=counts,dev=case["dev"],
                required_dev=sum(v["success"] for v in dev if devcats[v["name"]]["kind"]=="detour"),
                hits=len(hits),sampled=stats,commands=case["budget"],updates=case["updates"],source=digest(folder/"summary.json"),
                tape=digest(target),weights=case["weights"])


@torch.inference_mode()
def main(check):
    torch.set_num_threads(1)
    register()
    bank,cases,before=controls()
    if check:
        print("checked",len(cases),{k:sum(t["success"]for t in v.values())for k,v in before.items()})
        return
    finished=read(RUN/"complete.json")
    assert finished["registration"]==digest(RUN/"registration.json")
    records=finished["outcomes"]+finished["repeat"]
    assert len(records)==len({(p["initial"],p["lesson"],p["seed"],p["planned_groups"])for p in records})==40
    cats=read(DEVINFO)["maps"]
    allpoints=[]
    for case in records:
        if (HERE/"verified-target.json").exists():return
        item=point(case,bank,cases,before,cats)
        allpoints.append(item)
        if len(allpoints)%10==0:print("verified",len(allpoints),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),complete=digest(RUN/"complete.json"),
        samples=allpoints,greedy_rides=len(allpoints)*62,controls=len(PARENTS)*62,
        training_commands=sum(v["commands"]for v in allpoints if v["groups"]==42)))
    print("ok",len(allpoints))


if __name__=="__main__":
    assert sys.argv[1:]in ([],["--check"])
    main(bool(sys.argv[1:]))
