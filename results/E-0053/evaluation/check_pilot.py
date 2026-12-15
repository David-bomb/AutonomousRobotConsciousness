"""Recompute both E53 pilot changes from fixed inputs and state dictionaries on CPU."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

EV = Path(__file__).resolve().parent
ROOT = EV.parent
RUN = ROOT/"runs"
sys.path.insert(0,str(ROOT))
from physical_policy import make_actor


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def group(k):
    return "gate" if k.startswith("gate.") else k.split(".")[1]


def main():
    torch.set_num_threads(1)
    start = RUN/"P00/initial.pt"
    report, both = {}, []
    for arm in "AB":
        folder = RUN/("P02"+arm)
        end = folder/"u-00016.pt"
        result = read(folder/"result.json")
        assert sha256(end.read_bytes()).hexdigest()==result["weights"] and result["N"]==16
        init, learned = make_actor(arm,start), make_actor(arm,end)
        primary = sorted(rows(folder/"episodes.jsonl"),key=lambda r:r["serial"])
        assert len(primary)==16 and [r["serial"] for r in primary]==list(range(16))
        both.append(primary)
        stats, = rows(folder/"updates.jsonl")
        probe = stats["probe"]
        err = max(abs(np.asarray(probe["prob_taken"])/np.exp(probe["old_logp"])-1))
        assert err < .0001
        assert min(stats["derivatives"].values())>0 and stats["peak_reserved"] <= 1800*2**20
        with np.load(folder/"probe.npz",allow_pickle=False) as z:
            xx = [torch.from_numpy(z["x"+str(i)]) for i in range(6)]
            pre = init(*xx)[0]
            with torch.no_grad():
                post = learned(*xx)[0]
            assert np.allclose(pre.detach().numpy(),z["before"],atol=1e-5,rtol=1e-5)
            assert np.allclose(post.numpy(),z["after"],atol=1e-5,rtol=1e-5)
        n = len(pre)
        commands = torch.tensor([int(a) for r in primary for a in r["moves"]][:n])
        selected = pre[torch.arange(n),commands]
        loss = -selected.log().mean()
        loss.backward()
        gradients, deltas = {}, {}
        after_params = dict(learned.named_parameters())
        for key,v in init.named_parameters():
            g = group(key)
            norm = float(v.grad.norm()) if v.grad is not None else 0.
            gradients[g] = max(gradients.get(g,0.),norm)
            delta = float((v.detach()-after_params[key].detach()).abs().max())
            deltas[g] = max(deltas.get(g,0.),delta)
            if arm=="B" and g not in ("direct","point","gate"):
                assert v.grad is None and torch.equal(v,after_params[key])
        for g in gradients:
            if arm=="A" or g in ("direct","point","gate"):
                assert min(gradients[g], deltas[g])>0, (arm,g)
        report[arm] = dict(steps=sum(r["steps"] for r in primary),selected_logp_gradient=gradients,
                           weight_max_delta=deltas,initial_ratio_error=err,seconds=result["seconds"],
                           independent_panel_delta=float((post-pre.detach()).abs().max()),
                           checkpoint_sha256=result["weights"],first_minibatch_gradient=stats["grad_by_group"])
    assert both[0]==both[1]
    budget=read(ROOT/"budget.json")
    total = sum(report[k]["seconds"] for k in "AB")
    choices = (32,64,128,256,512,1024,2048,4096,8192)
    assert budget["N"]==max([32]+[x for x in choices if x*total/16<=3600])
    report["budget"]=budget
    with (EV/"pilot-audit.json").open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2)
        file.write("\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
