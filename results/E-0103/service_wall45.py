"""Сверка первого улучшения после изучения стен с лидером 44 на исходных учебных картах."""
from collections import Counter,defaultdict
from pathlib import Path
import torch

from service_followup_report import inspect
from service_cycle44 import LEADER as BASE,RUNS
from service_margin44 import OUT as TRIAL
from retry_candidates import rides
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE, SEED, course,digest,read

OUT=HERE/"wall45-native"
LEADER=HERE/"margin44-training/walls-first/models/warm/128"

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=LEADER/"weights.pt"
    base=read(RUNS/"leader/result.json")
    assert read(RUNS/"leader/registration.json")["actor"]==digest(BASE/"weights.pt")
    verified=read(LEADER/"dev-native-cpu-replay.json")
    assert verified["all_records_equal"] and verified["dev"]==45 and verified["weights"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"leader/result.json"),trial=digest(TRIAL/"result.json"),diagnostic="Native greedy rides on 960 train after selection of wall-weight preparation. No updates, no evaluation examples. Counts as training diagnostic only."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"leader"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    first=set(read(TRIAL/"result.json")["rescued"]["first"])
    stats=defaultdict(Counter)
    receipts={}
    net=network(actor)
    for i in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        part=rows[i:i+20]
        tape=OUT/f"{i:04d}.json"
        if not tape.exists():course.register(tape,rides(net,part,0.,SEED))
        receipts[tape.name]=digest(tape)
        for x,t in zip(part,read(tape),strict=True):
            obs=inspect(x,t)
            old=original[x["name"]]
            assert t["name"]==old["name"]
            obs.update(gained=t["success"] and not old["success"],lost=old["success"] and not t["success"],
                       changed=old["commands"]!=t["commands"],first=old["commands"][0]!=t["commands"][0])
            tags=["all",x["family"],"first_rescue" if x["task_id"] in first else "other"]
            for name in tags:stats[name].update(obs)
        if i%200==0:print(i,stats["all"],flush=True)
    assert stats["all"]["n"]==960
    course.register(OUT/"result.json",dict(files=receipts,registration=digest(OUT/"registration.json"),train=stats))
    print(stats["all"],stats["first_rescue"],flush=True)

if __name__=="__main__":main()
