"""Проверить геометрии, учебные решения донора и воспроизводимость двух расписаний."""
from collections import Counter, defaultdict
from pathlib import Path
import pickle
from unittest.mock import patch

import torch

from frontier_data import BANDS, FOLDER, shape
from measure import event
from parent_course import ParentSchedule, VARIANTS, assess, first_unfinished
from parent_tasks import OUT
from policy_impl import Navigator, batch
from protocol import HERE, SEED, course, digest, read


def main():
    torch.set_num_threads(1)
    tasks_file=OUT/"tasks.json"
    spec=read(tasks_file)
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    heldout={r["geometry"] for pool in read(FOLDER/"probe.json").values() for r in pool}
    excluded=heldout|{shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    cases=spec["selected"]
    parent_by_task={}
    ordered=[]
    families={}
    for family,group in cases.items():
        assert len(group)==12
        for case in group:
            geom=case["parent"]
            families[geom]=family
            starts=[rows[t] for t in case["tasks"]]
            assert geom not in excluded and {shape(r["grid"]) for r in starts}=={geom}
            assert len({(r["fuel"],r["health"],course.locate(r["grid"],"B")) for r in starts})==1
            lengths=[r["feasible_length"] for r in starts]
            assert len(lengths)==6 and all(a<b for a,b in zip(lengths,lengths[1:]))
            for i,r in enumerate(starts):
                assert r["task_id"] not in parent_by_task and "train" in r["name"]
                parent_by_task[r["task_id"]]=(geom,i)
            ordered.extend(starts)
    assert len(ordered)==720 and len(families)==120 and len(cases)==10 and len(heldout)==40
    assert [first_unfinished(flags) for flags in ([False]*6,[True,False,True,True,True,True],[True]*6)]==[0,1,5]
    folder=HERE/"baselines"/f"grpo-{SEED}"
    target=folder/"parent-train"
    weights=folder/"weights.pt"
    if not (target/"result.json").exists():
        net=Navigator().eval()
        net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
        with torch.inference_mode(),patch.object(course,"note",event),patch.object(course.trainer,"tensors",lambda observations:batch(observations,"cpu")):
            course.evaluate(net,ordered,target,weights)
    donor=assess(folder,cases,rows)
    course.register(OUT/"donor.json",donor)
    decision=OUT/"decisions"/"preflight.json"
    course.register(decision,donor)
    schedules=[]
    for variant in VARIANTS:
        schedule=ParentSchedule(bank,SEED)
        schedule.begin_block(dict(course=variant,levels_file=decision.name,levels_sha=digest(decision)))
        schedules.append(schedule)
    histories=defaultdict(list)
    family_draws=Counter()
    retry=ordered[0]["task_id"]
    for turn in range(2400):
        if turn%10==9:
            for schedule in schedules:
                schedule.weak.add(retry)
        (u,uk),(a,ak)=[schedule.next() for schedule in schedules]
        if turn%10<6:
            parent,level=parent_by_task[u]
            other,adapted=parent_by_task[a]
            assert parent==other and adapted==donor["first_unfinished"][parent]
            assert uk==BANDS[level] and ak==BANDS[adapted]
            histories[parent].append(level)
        elif turn%10 in (6,7,8):
            assert (u,uk)==(a,ak)
        else:
            assert (u,uk)==(a,ak)==(retry,"retry")
        if turn%10<8:
            family_draws[families[parent_by_task[u][0]]]+=1
        if turn==912:
            copies=[pickle.loads(pickle.dumps(s)) for s in schedules]
            originals=[pickle.loads(pickle.dumps(s)) for s in schedules]
            assert [[s.next() for _ in range(140)] for s in copies]==[[s.next() for _ in range(140)] for s in originals]
    assert len(histories)==120 and set(family_draws.values())=={192}
    for history in histories.values():
        for offset in range(0,len(history),6):
            part=history[offset:offset+6]
            assert len(set(part))==len(part)
    wins=Counter()
    names={r["name"]:r["task_id"] for r in ordered}
    for r in read(target/"rides.json"):
        if r["status"]=="SUCCESS":
            wins[BANDS[parent_by_task[names[r["name"]]][1]]]+=1
    course.register(OUT/"check.json",dict(driver=digest(HERE/"parent_course.py"),tasks=digest(tasks_file),
                    check=digest(Path(__file__)),paired_draws=2400,parents=120,families=10,
                    split="No geometry shared with 40 curriculum probes, 100 stage or 100 dev",
                    train_wins_by_band=wins,train_wins=donor["wins"],donor=digest(OUT/"donor.json"),
                    tape=digest(target/"rides.json")))
    print("Donor training finishes",donor["wins"],"/720",dict(wins),"first unfinished",donor["by_level"],flush=True)


if __name__=="__main__":
    main()
