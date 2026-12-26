"""Проверка LLDS на неизменных параметрах до первого шага Adam."""
import copy
from pathlib import Path
from unittest.mock import patch
import json
import torch

import service_temperature46 as trial
from service_temperature46 import HERE, SEED, LEADER, TEMPS, COLUMNS, measure, window, paired, night, base, read, course, digest
import objectives

OUT=HERE/"llds46-probe-v2"

def zero_gradient(x,old):
    return .2*torch.relu(old-x).mean()

@patch.object(window,"COLUMNS",COLUMNS)
def main():
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),driver=digest(trial.OUT/"registration.json"),actor=digest(LEADER/"weights.pt"),
        objectives=digest(HERE/"objectives.py"),sampler=digest(HERE/"night.py"),seed=SEED,train=digest(base.FOLDER/"train.json"),device="cuda",group=4,
        supersedes=digest(HERE/"llds46-probe/result.json"),fix="Apply column restriction during backward, not just at setup. Previous gradient norm read inactive columns.",design="Reconstruct the first LLDS group at all three temperatures exactly, before training. Compare unchanged weights under rollout and shuffled update batching versus frozen same-batch reference for the LLDS hinge. Zero-advantage diagnostic without any optimizer step. Full original group must match saved training trajectories."))
    _,rows=paired.pools_and_rows()
    results={}
    for arm,temp in TEMPS.items():
        name=f"llds-g4-temperature46-{arm}-s{SEED}-{base.FRONT}"
        path=HERE/"runs"/name
        first=json.loads((path/"groups.jsonl").read_bytes().splitlines()[0])
        assert first["group"]==1 and "train" in rows[first["task"]]["name"]
        learner=measure.initialize("grpo",SEED)
        learner.net.load_state_dict(window.state(LEADER))
        window.limit(learner.net)
        hook=night.training_temperature(learner.net,temp)
        frozen=copy.deepcopy(learner.net).requires_grad_(False)
        paths,records=night.collect(learner,rows[first["task"]],4)
        assert records==first["rides"]
        examples=[p for seq in paths for p in seq]
        learner.rng.shuffle(examples)
        n=learner.cfg["batch"]
        stats=[]
        # Keep the actual first 8 minibatches. Do not advance the optimizer.
        for j in range(0,min(len(examples),8*n),n):
            part=examples[j:j+n]
            cur,old=objectives.logps(learner,part)
            with torch.no_grad():same=objectives.logps(type("Teacher",(),{"net":frozen}),part)[0]
            assert torch.equal(cur,same)
            zeros=torch.zeros_like(cur)
            original=objectives.token_loss("llds",cur,old,zeros,torch.ones_like(cur),1.)[0]
            calibrated=zero_gradient(cur,same)
            assert torch.allclose(original,zero_gradient(cur,old))
            def norm(v):
                g=torch.autograd.grad(v,learner.net.head[0].weight,retain_graph=True)[0]
                assert torch.equal(torch.linalg.vector_norm(g[:,COLUMNS])==0,torch.linalg.vector_norm(g)==0)
                assert window.COLUMNS==COLUMNS
                return float(torch.linalg.vector_norm(g[:,COLUMNS]))
            stats.append(dict(n=len(part),logp_max_delta=float((cur-old).abs().max().detach()),down=int((cur<old).sum()),
                            up=int((cur>old).sum()),initial_loss=float(original.detach()),matched_loss=float(calibrated.detach()),
                            initial_grad=norm(original),matched_grad=norm(calibrated)))
        assert all(t["matched_loss"]==0 and t["matched_grad"]==0 for t in stats)
        if hook:hook.remove()
        assert not learner.optim.state
        results[arm]=dict(temperature=temp,task=first["task"],wins=first["wins"],commands=first["commands"],same_trajectories=True,
                          batch=n,raw_grad_max=max(v["initial_grad"] for v in stats),stats=stats)
        print(arm,first["wins"],first["commands"],stats[0],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),device=torch.cuda.get_device_name(),groups=results))

if __name__=="__main__":main()
