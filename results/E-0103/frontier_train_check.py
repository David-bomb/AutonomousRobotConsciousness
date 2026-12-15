"""Жадная проверка тренировочных задач текущей ступени до и после блока на одинаковых картах."""
from collections import Counter, defaultdict
import json
import random
import torch

from retry_candidates import rides
from frontier_data import BANDS, FOLDER
from protocol import HERE, SEED, course, digest, read
from policy_impl import Navigator

def load(weights):
    net=Navigator()
    net.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu")["state"])
    return net.eval()

def evaluate(net,rows):
    return [r for i in range(0,len(rows),20) for r in rides(net,rows[i:i+20],0.,SEED)]

def main():
    torch.set_num_threads(1)
    bank={b:{r["task_id"]:r for r in v} for b,v in read(FOLDER/"train.json").items()}
    probe=read(FOLDER/"probe.json")
    parent=HERE/"runs"/f"grpo-g4-grpo-s{SEED}-family-frontier"
    previous=HERE/"baselines"/f"grpo-{SEED}"
    prior_commands=0
    snapshots=sorted(parent.glob("*/frontier-probe.json"),key=lambda p:int(p.parent.name))
    for file in snapshots:
        folder=file.parent
        summary=read(folder/"summary.json")
        cap=summary["commands"]
        band=BANDS[summary["config"]["level"]]
        output=folder/"train-distance-check.json"
        if not output.exists():
            seen=defaultdict(set)
            visits=Counter()
            with (parent/"groups.jsonl").open(encoding="utf-8") as tape:
                for line in tape:
                    group=json.loads(line)
                    tid=group["task"]
                    if prior_commands<group["commands"]<=cap and tid in bank[band]:
                        family=bank[band][tid]["family"]
                        seen[family].add(tid)
                        visits[family]+=1
                    if group["commands"]>=cap:
                        break
            samples=[]
            for family,keys in sorted(seen.items()):
                samples.extend(random.Random(f"E103-seen/{folder.name}/{family}").sample(sorted(keys),min(4,len(keys))))
            assert samples
            training=[bank[band][k] for k in samples]
            before=load(previous/"weights.pt")
            after=load(folder/"weights.pt")
            trained_old=evaluate(before,training)
            trained_new=evaluate(after,training)
            stage=evaluate(after,probe[band])
            saved={r["name"]:r for r in read(folder/"frontier-probe"/band/"rides.json")}
            assert all(saved[r["name"]]==r for r in stage)
            history=folder/"train-distance"
            course.register(history/"before.json",trained_old)
            course.register(history/"after.json",trained_new)
            def wins(rows):return sum(r["status"]=="SUCCESS" for r in rows)
            prior=read(previous/"frontier-probe.json")["scores"][band]
            course.register(output,dict(band=band,per_family=summary["config"]["per_family"],groups_per_family=visits,
                distinct_train_tasks=sum(len(v) for v in seen.values()),sample_ids=samples,
                train=[wins(trained_old),wins(trained_new),len(samples)],heldout=[prior["wins"],wins(stage),len(stage)],
                cpu_matches_saved_cuda_actions=True,old_weights=digest(previous/"weights.pt"),new_weights=summary["weights"]))
        x=read(output)
        print(folder.name,x["band"],x["distinct_train_tasks"],x["train"],x["heldout"],flush=True)
        previous=folder
        prior_commands=cap

if __name__=="__main__":
    main()
