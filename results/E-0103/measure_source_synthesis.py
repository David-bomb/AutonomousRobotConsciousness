"""Измерить единственный отобранный синтез перед передачей в онлайн-GRPO."""
from pathlib import Path
from unittest.mock import patch
import torch

from frontier_data import FOLDER
import measure
from policy_impl import Navigator, batch
from protocol import SEED, course, digest, read
from replay_leader import replay
from retry_candidates import rides
from service_goal_holdout import OUT as PAIRS
from service_source_transfer import OUT


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    screen=read(OUT/"screen.json")
    key=screen["nominee"]
    if key is None:
        return
    folder=OUT/"candidates"/key
    path=folder/"weights.pt"
    course.register(folder/"baseline-registration.json",dict(code=digest(Path(__file__)),screen=digest(OUT/"screen.json"),
                    weights=digest(path),design="Measure only the preselected single network on full native dev and stage. "
                    "Standard CPU greedy scorer plus independent native re-drive of every dev tape. "
                    "Also measure original held40 and the 17 separate matched service pairs. No gradient updates."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
    if not (folder/"summary.json").exists():
        with patch.object(course.trainer,"tensors",lambda xs:batch(xs,"cpu")):
            results=measure.measure(net,path,folder)
        course.register(folder/"summary.json",dict(results,config=dict(budget=0)))
    proof=replay(folder)
    held=read(FOLDER/"probe.json")["native"]
    service=read(PAIRS/"probe.json")
    scores={}
    for tag,group in [("native",held),*service.items()]:
        f=folder/("held-"+tag+".json")
        if not f.exists(): course.register(f,rides(net,group,0.,SEED))
        rr=read(f)
        assert [r["name"] for r in rr]==[r["name"] for r in group]
        scores[tag]=dict(n=len(rr),wins=sum(r["success"] for r in rr))
    course.register(folder/"baseline-check.json",dict(registration=digest(folder/"baseline-registration.json"),
                    dev=proof["dev"],commands=proof["commands"],stage=read(folder/"summary.json")["stage"],held=scores))
    print("Selected single mean",proof["dev"],proof["commands"],scores,flush=True)


if __name__=="__main__":
    main()
