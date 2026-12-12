"""Подтвердить сокращение записей на 725 картах, не меняя исходные учебные банки."""
from collections import Counter
from pathlib import Path
import remaining_native_training as exp
from frontier_data import FOLDER
from protocol import HERE, course, digest, read
import trace_loops
from rotation_probe import transformed, action_map

OUT=HERE/"remaining-loops"


def main():
    spec=read(exp.OUT/"registration.json")
    assert digest(exp.BANK/"result.json")==spec["bank"]
    assert digest(exp.ACQUIRED/"result.json")==spec["additional"]
    assert digest(FOLDER/"train.json")==spec["train"]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),source=digest(exp.OUT/"registration.json"),
        inventory=digest(HERE/"remaining-commands/inventory.json"),replay=digest(Path(trace_loops.__file__)),
        transform=digest(HERE/"rotation_probe.py"),design="Check the pre-existing last-exit rule on 725 train tapes "
        "and all changed tapes under every physical orientation. Keep observed actions only. No updates to any active bank."))
    old=read(exp.BANK/"result.json")["best"]
    new=read(exp.ACQUIRED/"result.json")["new"]
    tasks={row["task_id"]:row for row in read(FOLDER/"train.json")["native"]}
    assert len(old)==703 and len(new)==22 and not old.keys()&new.keys()
    details={}
    counts={}
    for group,records in (("new",new),("previous",old)):
        n=Counter()
        for tid,v in records.items():
            if (HERE/"verified-target.json").exists():return
            row=tasks[tid]
            assert "train" in row["name"]
            raw=v["record"]
            case=trace_loops.verify(row,raw)
            verified=case["verified"]
            tape=verified or raw
            n.update(maps=1,steps=raw["steps"],bumps=raw["bumps"],kept=tape["steps"],kept_bumps=tape["bumps"],
                     shorter=tape["steps"]<raw["steps"],rejected=verified is None,won=tape["success"])
            if tape["steps"]<raw["steps"]:
                for ori in range(1,8):
                    mirror,k=divmod(ori,4)
                    mapping=action_map(k,bool(mirror))
                    changed=transformed(row,k,bool(mirror))
                    native=course.CourseRide(changed)
                    for j,c in enumerate(raw["commands"],1):
                        assert native.step(mapping[int(c)])[1]==(j==raw["steps"])
                    original=native.record()
                    assert all(original[z]==raw[z] for z in ("success","steps","actual_return","shortest","bumps"))
                    trial=trace_loops.verify(changed,original)
                    assert trial["indices"]==case["indices"] and trial["verified"]["success"]
                    assert trial["verified"]["actual_return"]==tape["actual_return"]
                    n.update(transforms=1)
            details[tid]=case
        counts[group]=n
        print(group,dict(n),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,maps=details))


if __name__=="__main__":main()
