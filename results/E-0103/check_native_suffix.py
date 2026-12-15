"""Проверка одинакового выбора карт, восстановления и границы авторства команд."""
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import native_suffix_course as training
from frontier_data import FOLDER
from native_success_inventory import OUT as ARCHIVE
from native_suffix_probe import OUT, PARENT
from policy_impl import Navigator, batch, encode
from protocol import HERE, SEED, course, digest, read


def main():
    torch.set_num_threads(1)
    spec=training.register()
    bank=read(FOLDER/"train.json")
    solved=read(ARCHIVE/"success-inventory.json")["best"]
    a,b=(training.SuffixSchedule(bank,SEED) for _ in range(2))
    for schedule,name in zip((a,b),training.VARIANTS,strict=True):
        schedule.begin_block(dict(course=name))
    for i in range(2000):
        left,lk=a.next()
        right,rk=b.next()
        assert left==right
        if i%10<7:
            assert left in solved
        else:
            assert left not in solved
        if i%10==9:
            assert left==previous
        previous=left
        a.observe_group(lk,i%5,4)
        b.observe_group(rk,(i//3)%5,4)
        if i==999:
            restored=pickle.loads(pickle.dumps(b))
        if i>999:
            assert restored.next()==(right,rk)
            restored.observe_group(rk,(i//3)%5,4)
        assert max(b.level.values(),default=0)<len(b.bands)
    rows={r["task_id"]:r for r in bank["native"]}
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    learner=SimpleNamespace(net=net)
    tasks=read(OUT/"probe-registration.json")["cases"]
    total=forced=active=0
    with patch.object(training.night,"tensors",lambda s:batch(s,"cpu")):
        for i in range(0,len(tasks),8):
            tid=tasks[i]
            row=rows[tid]
            for remaining in (0,8,32):
                prefix=solved[tid]["commands"][:-remaining] if remaining else ""
                torch.manual_seed(103250+i)
                wrapped,records=training.collect(learner,row,4,prefix)
                if not prefix:
                    torch.manual_seed(103250+i)
                    baseline,expected=training.original_collect(learner,row,4)
                    assert expected==records
                for trip,record in zip(wrapped,records,strict=True):
                    env=course.CourseRide(row)
                    for j,move in enumerate(record["commands"]):
                        if j>=len(prefix):
                            feature,action,old=trip.fresh[j-len(prefix)]
                            reference=encode(env.view())
                            assert (feature[0]==reference[0]).all() and tuple(feature[1])==tuple(reference[1]) and (feature[2]==reference[2]).all()
                            assert action==int(move) and old<=0
                        assert env.step(int(move))[1]==(j+1==record["steps"])
                    assert env.record()==record
                    total+=len(trip)
                    forced+=len(prefix)
                    active+=len(trip.fresh)
    assert total==forced+active and min(forced,active)>0
    report=dict(driver=spec["code"]["native_suffix_course.py"],script=digest(Path(__file__)),
                registration=digest(OUT/"training-registration.json"),groups_compared=2000,resumed_groups=1000,
                native_rides=120,physical_commands=total,archive_prefix=forced,actor_selected=active,
                observations_match=True,unprefilled_control_equals_original=True)
    course.register(OUT/"training-check.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
