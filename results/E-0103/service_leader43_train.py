"""После оценки на dev сверить три варианта с 43 на исходных train и моменты разворотов."""
from collections import Counter,defaultdict
from pathlib import Path
import torch

from service_followup_report import load, inspect, TRAPS, SOURCE
from retry_candidates import rides
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE, SEED, course,digest,read

OUT=HERE/"leaf43-native"
SOURCES={"first":HERE/"runs/grpo-g4-diagrl-first-four-s95002-elite-transfer/16384","second":HERE/"runs/grpo-g4-diagrl-second-four-s95002-elite-transfer/16384",
         "long":HERE/"runs/grpo-g4-diagrl-long-four-s95002-elite-transfer/4096"}


@torch.inference_mode()
def report(seed,rows,labels):
    source=SOURCES[seed]
    sha=digest(source/"weights.pt")
    verified=read(source/"dev-native-cpu-replay.json")
    assert verified["all_records_equal"] and verified["dev"]==43 and verified["weights"]==sha
    dest=OUT/str(seed)
    spec=dict(code=digest(Path(__file__)),actor=sha,train=digest(FOLDER/"train.json"),old=digest(SOURCE/"result.json"),
        first=digest(TRAPS/"result.json"),diagnostic="Native greedy on 960 train after selection of these checkpoints on dev. No training or dev inference here.")
    course.register(dest/"registration.json",spec)
    if (dest/"result.json").exists():return read(dest/"result.json")
    net=network(source/"weights.pt")
    stats=defaultdict(Counter)
    receipts={}
    for i in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        part=rows[i:i+20]
        tape=dest/f"{i:04d}.json"
        if not tape.exists():course.register(tape,rides(net,part,0.,SEED))
        receipts[tape.name]=digest(tape)
        for x,t in zip(part,read(tape),strict=True):
            obs=inspect(x,t)
            for name in ("all",*labels[x["task_id"]],x["family"]):stats[name].update(obs)
    assert stats["all"]["n"]==960
    summary=dict(files=receipts,registration=digest(dest/"registration.json"),train=stats)
    course.register(dest/"result.json",summary)
    return summary


def main():
    torch.set_num_threads(1)
    rows,labels=load()
    for seed in SOURCES:
        data=report(seed,rows,labels)
        if data is None:return
        t=data["train"]
        print(seed,t["all"],{k:t[k]["wins"] for k in ("old_win","old_leaf","on_path","detour")},flush=True)


if __name__=="__main__":main()
