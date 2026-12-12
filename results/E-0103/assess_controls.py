"""Жадные учебные измерения для контрольных seed, у которых ранее записывались только dev и этапы."""
from pathlib import Path
from unittest.mock import patch
import torch

from frontier_data import FOLDER
from measure import event
from policy_impl import Navigator, batch
from protocol import HERE, course, digest, read
from retry_candidates import OUT


def main():
    torch.set_num_threads(1)
    labels=read(OUT/"candidates.json")["labels"]
    rows={r["task_id"]:r for pool in read(FOLDER/"train.json").values() for r in pool}
    tasks=[rows[tid] for tid in labels]
    names={r["name"] for r in tasks}
    assert len(tasks)==len(names)==720 and all("train" in name for name in names)
    for file in sorted((HERE/"runs").glob("grpo-g4-grpo-*-retry-uniform/*/summary.json")):
        folder=file.parent
        target=folder/"train-720"
        if (target/"result.json").exists():
            continue
        point=read(file)
        weights=folder/"weights.pt"
        assert digest(weights)==point["weights"]
        net=Navigator()
        net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
        net.eval()
        with torch.inference_mode(),patch.object(course,"note",event),patch.object(course.trainer,"tensors",lambda observations:batch(observations,"cpu")):
            course.evaluate(net,tasks,target,weights)
        records=read(target/"rides.json")
        assert len(records)==len(names) and {r["name"] for r in records}==names
        plan=read(target/"plan.json")
        assert plan["weights"]==point["weights"] and plan["greedy"]
        course.register(target/"frozen-cpu.json",dict(script=digest(Path(__file__)),device="cpu",weights=point["weights"],
                        count=len(records),tape=digest(target/"rides.json")))
        print(folder.parent.name,folder.name,sum(r["status"]=="SUCCESS" for r in records),flush=True)


if __name__=="__main__":
    main()
