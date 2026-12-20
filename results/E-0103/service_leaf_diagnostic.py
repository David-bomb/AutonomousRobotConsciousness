"""После посадки в тупик. Проверяются только уже записанные попытки на train."""
from collections import Counter
from pathlib import Path
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from service_stuck_profile import OUT
from loop39_rescue import OUT as TRIALS

def main():
    report=read(OUT/"result.json")
    trials=read(TRIALS/"result.json")
    tasks={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    counts=Counter()
    for tid,case in report["cases"].items():
        if case["visible_degree"]!=1: continue
        file=TRIALS/"cases"/(tid+".json")
        assert trials["files"][tid]==digest(file)
        rec=read(file)
        cy=rec["cycle"]
        assert rec["enabled"] and cy["period"]==1 and cy["repeat"]==case["at"]
        row=tasks[tid]
        assert "train" in row["name"] and case["previous"] in range(4)
        loss=read(HERE/"native-loss-order/train"/(row["name"]+".json"))
        counts["cases"]+=1
        for label in ("enter","repeat"):
            j=cy[label]
            prefix=label+"_"
            can_finish=j<loss["lost_at"]
            counts[prefix+"physically_possible"]+=int(can_finish)
            options=rec["trials"][label]
            assert len(options)==7
            t=options[str((case["previous"]+2)%4)]
            sim=course.CourseRide(row)
            path=[sim.view().position]
            for a in t["commands"]:
                sim.step(int(a))
                path.append(sim.view().position)
            assert sim.record()==t and path[j]!=path[j+1]
            success=bool(t["success"])
            assert not success or can_finish
            counts[prefix+"any_single_success"]+=int(any(z["success"] for z in options.values()))
            counts[prefix+"exit_success"]+=int(success)
            counts[prefix+"dead_before_exit"]+=int(not can_finish)
            if not can_finish or success: continue
            back=path[j] in path[j+2:]
            counts[prefix+"returned_after_exit"]+=int(back)
            counts[prefix+"immediate_back"]+=int(back and path[j+2]==path[j])
            counts[prefix+"new_failure_elsewhere"]+=int(not back)
    assert counts["cases"]==213
    course.register(OUT/"single-step.json",dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
        profile=digest(OUT/"result.json"),archive=digest(TRIALS/"result.json"),recheck=digest(HERE/"native-loss-order/crosscheck.json"),
        role="diagnostic only",counts=counts))
    print(counts)


if __name__=="__main__":
    main()
