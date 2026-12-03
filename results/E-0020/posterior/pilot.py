"""Registered CPU/GPU E20-P00..P03. Explicit train/dev allowlist inherited from S."""
import argparse
import importlib.util
import json
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from policy_impl import Actor, HERE, ROOT, SPATIAL

spec=importlib.util.spec_from_file_location("e20_p_shared_rollouts",SPATIAL/"pilot.py")
shared=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
assert shared.HERE==HERE
RUNS=HERE/"runs"
INITIAL=SPATIAL/"runs/E20-S01/u4.pt"
INITIAL_SHA="54387877e5bdf3eb75f61cd942db11b0e7046be34be4ebe947bb6feae9c3d4f1"
CHECKPOINTS=(8,16,24)
SEED=204732


def update_actor(net,opt,batch):
    t,a,mask,act,old,ret=batch
    adv=((ret-ret.mean())/(ret.std(unbiased=False)+1e-8)).float()
    initial=[p.detach().clone() for p in net.parameters()]
    # Bound diagnostic working memory even if a service loop lasts the full horizon.
    probe=slice(0, min(len(t),2048))
    with torch.no_grad(): before=net(t[probe],a[probe],mask[probe])
    grads=[]
    for _ in range(3):
        for idx in torch.randperm(len(t),device=t.device).split(512):
            scores=net(t[idx],a[idx],mask[idx]).log_softmax(-1)
            ratio=(scores.gather(1,act[idx,None]).squeeze(1)-old[idx]).exp()
            loss=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
            opt.zero_grad()
            loss.backward()
            grads.append(torch.nn.utils.clip_grad_norm_(net.parameters(),1).item())
            opt.step()
    with torch.no_grad():
        after=net(t[probe],a[probe],mask[probe])
        delta=sum((p-q).square().sum() for p,q in zip(net.parameters(),initial)).sqrt().item()
    return dict(steps=len(t),probe_size=len(before),mean_return=ret.mean().item(),
                parameter_delta_l2=delta,logit_delta_max=(after-before).abs().max().item(),
                changed_greedy_samples=int((after.argmax(-1)!=before.argmax(-1)).sum()),
                grad_max=max(grads),device=str(t.device),cuda=torch.cuda.get_device_name(),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())


def train(out):
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    net=shared.load_net(RUNS/"E20-P00/initial.pt").cuda()
    optimizer=torch.optim.Adam(net.parameters(),lr=.003)
    rng=np.random.default_rng(SEED)
    by_family=defaultdict(list)
    for case in shared.bank("train"):by_family[case[0]].append(case)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for u in range(1,25):
            cases=[group[i] for _,group in sorted(by_family.items()) for i in rng.choice(len(group),2,replace=False)]
            start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            batch=shared.episode_batch(cases,net,pool,int(rng.integers(2**32)),out/"train.jsonl",u)
            report=update_actor(net,optimizer,batch)
            report.update(update=u,seconds=time.monotonic()-start)
            shared.append(out/"updates.jsonl",report)
            print(report,flush=True)
            if not (report["parameter_delta_l2"]>0 and report["logit_delta_max"]>0):
                raise RuntimeError("Missing physical-policy update")
            if report["peak_reserved"]>.6*1024**3:raise RuntimeError("GPU memory threshold exceeded")
            if u in CHECKPOINTS:
                weights=out/f"u{u}.pt"
                torch.save({k:v.cpu() for k,v in net.state_dict().items()},weights)
                shared.save(out/f"u{u}.json",dict(sha256=shared.digest(weights)))


def run(phase):
    out=RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    deps=[HERE/p for p in ("pilot.py","policy_impl.py","worlds.cpp","worlds.dll","protocol.md")]
    deps+=[SPATIAL/p for p in ("pilot.py","policy_impl.py","spatial.cpp","spatial.dll")]
    deps+=[shared.E18/"policy.py",INITIAL]+[ROOT/f"maze/{p}.py" for p in ("environment","memory","levels","grid","interface")]
    shared.save(out/"input.json",dict(code={p.relative_to(ROOT).as_posix():shared.digest(p) for p in deps},
                                     python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                                     numpy=np.__version__,banks=shared.HASH,seed=SEED if phase=="E20-P01" else 204731))
    try:
        if shared.digest(INITIAL)!=INITIAL_SHA:raise RuntimeError("S02-u4 changed")
        torch.manual_seed(SEED if phase=="E20-P01" else 204731)
        torch.set_num_threads(1)
        if phase=="E20-P00":
            net=Actor()
            missing,extra=net.load_state_dict(torch.load(INITIAL,weights_only=True),strict=False)
            assert set(missing)=={"mix","goal_scale"} and not extra
            weights=out/"initial.pt"
            torch.save(net.state_dict(),weights)
            result=dict(weights=shared.digest(weights),**shared.eval_dev(out/"dev.jsonl",shared.bank("dev"),net))
        elif phase=="E20-P01":
            train(out)
            result=dict(updates=24)
        elif phase=="E20-P02":
            cases=shared.bank("dev")
            reports={}
            for u in CHECKPOINTS:
                weights=RUNS/"E20-P01"/f"u{u}.pt"
                reports[u]=dict(weights=shared.digest(weights),
                                **shared.eval_dev(out/f"u{u}.jsonl",cases,shared.load_net(weights)))
            result=dict(selected=max(reports,key=lambda k:reports[k]["success"]),results=reports)
        else:
            u=json.loads((RUNS/"E20-P02/summary.json").read_text())["selected"]
            weights=RUNS/"E20-P01"/f"u{u}.pt"
            result=dict(selected=u,weights=shared.digest(weights),
                        **shared.eval_dev(out/"dev.jsonl",shared.bank("dev"),shared.load_net(weights),False))
        shared.save(out/"summary.json",result)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=["E20-P00","E20-P01","E20-P02","E20-P03"])
    run(cli.parse_args().phase)
