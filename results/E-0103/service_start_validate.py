"""Подтвердить оценку по сохранённым суффиксам полными учебными поездками."""
from collections import Counter
import torch
from pathlib import Path
from frontier_data import FOLDER
from service_start44 import OUT as TRIAL
from service_start_units import OUT as TRAIN,UNITS
from retry_candidates import rides
from train_policy_drift import network
from protocol import HERE, SEED,course,digest,read

OUT=HERE/"start-units-check"

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    src=read(TRAIN/"nominations.json")
    point=max(src["points"],key=lambda p:p["diagnostic"]["first_lookups"])
    actor=TRAIN/point["arm"]/str(point["step"])/"weights.pt"
    assert point["weights"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        selection=digest(TRAIN/"nominations.json"),reference=digest(TRIAL/"result.json"),diagnostic="Confirm highest estimated number of training wins in phase 101 by full greedy rides in original simulator. Compare every command after first with the recorded suffix for that selected action. No held inputs or updates."))
    original={}
    for file,h in read(TRIAL/"result.json")["files"].items():
        f=TRIAL/file
        assert digest(f)==h
        original.update(read(f))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    stats=Counter()
    receipts={}
    mismatch=[]
    net=network(actor)
    for i in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        part=rows[i:i+20]
        tape=OUT/f"{i:04d}.json"
        if not tape.exists():course.register(tape,rides(net,part,0.,SEED))
        receipts[tape.name]=digest(tape)
        for x,t in zip(part,read(tape),strict=True):
            group=original[x["task_id"]]
            expected=group["rides"][int(t["commands"][0])]
            before=group["rides"][group["greedy"]]
            stats.update(n=1,wins=t["success"],gained=t["success"] and not before["success"],lost=not t["success"] and before["success"],
                         matches=t==expected,commands=t["steps"],changed_first=t["commands"][0]!=before["commands"][0])
            if expected!=t:mismatch.append(x["task_id"])
        if i%200==0:print(i,stats,flush=True)
    assert stats["n"]==960
    course.register(OUT/"result.json",dict(files=receipts,registration=digest(OUT/"registration.json"),train=stats,mismatch=mismatch))
    print(stats,flush=True)

if __name__=="__main__":main()
