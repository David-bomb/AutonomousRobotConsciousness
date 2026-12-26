"""N03. On-policy REINFORCE on registered native train starts."""
from collections import defaultdict
import json

import numpy as np
import torch

from policy_impl import Policy
from runtime import HERE, LIMIT, bank, evaluate, gpu_stats, restore, sha, trip, write


def fit(out):
    start_path = HERE / "runs/N01/geometry.pt"
    net = restore(start_path).cuda().eval()
    for parameter in net.roads.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(net.head.parameters(),lr=.006)
    torch.manual_seed(20473)
    rng = np.random.default_rng(20473)
    by_family = defaultdict(list)
    for row in bank("train") + bank("extra"):
        by_family[row["family"]].append(row)
    best = None
    fixed = []
    for step in range(1,13):
        old = {n:p.detach().clone() for n,p in net.head.named_parameters()}
        optimizer.zero_grad(set_to_none=True)
        for family in sorted(by_family):
            cases = by_family[family]
            row = cases[int(rng.integers(len(cases)))]
            result, choices = trip(row, Policy(net),rng)
            reward = result["success"]
            write(out,"train.jsonl",dict(update=step,reward=reward,**result))
            if step == 1:
                stride = max(1,len(choices)//16)
                fixed.extend(choices[::stride][:16])
            for i in range(0,len(choices),128):
                xx, pp, aa = zip(*choices[i:i+128])
                x = torch.from_numpy(np.stack(xx)).cuda()
                p = torch.from_numpy(np.stack(pp)).cuda()
                a = torch.tensor(aa,device="cuda")
                logp = (net.head(x,p)/.8).log_softmax(-1).gather(1,a[:,None]).sum()
                (-(reward-.5)*logp/len(by_family)).backward()
        fx,fp,_ = zip(*fixed)
        fx = torch.from_numpy(np.stack(fx)).cuda()
        fp = torch.from_numpy(np.stack(fp)).cuda()
        previous = net.head(fx,fp).detach()
        grad = float(torch.nn.utils.clip_grad_norm_(net.head.parameters(),2.))
        optimizer.step()
        with torch.no_grad():
            new = net.head(fx,fp)
            flips = int((new.argmax(-1)!=previous.argmax(-1)).sum())
            delta = float((new-previous).abs().max())
            diffs = {n:float((v-old[n]).abs().max()) for n,v in net.head.named_parameters()}
        stats = gpu_stats()
        write(out,"updates.jsonl",dict(step=step,grad=grad,parameters=diffs,logit_delta=delta,
                                      changed_argmax=flips,panel=len(fixed),**stats))
        print("RL",step,"delta",delta,"flips",flips,"peak",stats["reserved"],flush=True)
        if step==1 and (grad<=0 or max(diffs.values())<=0 or delta<=0):
            raise RuntimeError("no demonstrated CUDA return-driven change to action logits")
        if stats["reserved"] >= LIMIT:
            raise RuntimeError("registered memory bound exceeded")
        if step in (4,8,12):
            path = out / f"rl-{step:02}.pt"
            torch.save(net.state_dict(),path)
            score = evaluate(out, f"rl-{step:02}", restore(path))
            rank = (score["success"],-score["success_steps"])
            if best is None or rank>best:
                best = rank
                (out/"frozen.pt").write_bytes(path.read_bytes())
                (out/"selected.json").write_text(json.dumps(dict(step=step,rank=rank,
                    weights=sha(path),start_weights=sha(start_path))),encoding="utf-8")

