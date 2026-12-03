"""Registered E21-F00..F03. No dataset argument; explicit train and dev only."""
import argparse
import importlib.util
import json
import sys
import time
import traceback
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from policy_impl import Actor,Frozen,HERE,MOVES,ROOT

SPATIAL=ROOT/"results/E-0020/spatial"
spec=importlib.util.spec_from_file_location("e21_f_episodes",SPATIAL/"pilot.py")
shared=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
assert shared.HERE==HERE
RUNS=HERE/"runs"
SEED=213410
CHECKPOINTS=(8,16,24)


def dev_episode(case,net,exact):
    family,level=case
    env=shared.Environment(level)
    actor=Frozen(net,exact)
    commands,events=[],[]
    positions={env.position}
    growth=repeat=stale=max_stale=stalls=missing=0
    margins=[]
    while env.status is shared.Status.RUNNING:
        memory=env.view.memory
        move,h0,h1,nt=actor.inspect(shared.BlindView.observe(env.view))
        commands.append(MOVES.index(move))
        shared.step_record(env,move,events)
        if nt==0:missing+=1
        if memory!=env.view.memory:
            growth+=1;stale=0;positions={env.position}
        else:
            stale+=1;max_stale=max(max_stale,stale)
            repeat+=env.position in positions
            positions.add(env.position)
            stalls+=(h1>=h0-1e-5)
            margins.append(h0-h1)
    return dict(**shared.row_for(family,env,commands,events),growth_steps=growth,stale_revisits=repeat,
                longest_stable_segment=max_stale,nondescending_stable=stalls,no_terminal_steps=missing,
                min_stable_descent=min(margins,default=None))


def eval_dev(dest,cases,net,exact=True):
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(lambda c:dev_episode(c,net,exact),cases):
            shared.append(dest,row);rows.append(row)
    result=dict(n=len(rows),success=sum(r["success"] for r in rows),
                status=dict(Counter(r["status"] for r in rows)),
                families={f:sum(r["success"] for r in rows if r["family"]==f) for f,_ in cases},
                maps_with_stale_repeat=sum(r["stale_revisits"]>0 for r in rows),
                maps_with_nondescending_stable=sum(r["nondescending_stable"]>0 for r in rows),
                maps_without_terminal=sum(r["no_terminal_steps"]>0 for r in rows))
    print(dest.name,result,flush=True)
    return result


def update(net,opt,data):
    t,a,mask,act,old,ret=data
    adv=((ret-ret.mean())/(ret.std(unbiased=False)+1e-8)).float()
    initial=[p.detach().clone() for p in net.parameters()]
    panel=slice(0,min(512,len(t)))
    with torch.no_grad():before=net(t[panel],a[panel],mask[panel])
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
        after=net(t[panel],a[panel],mask[panel])
        delta=sum((p-q).square().sum() for p,q in zip(net.parameters(),initial)).sqrt().item()
    return dict(steps=len(t),probe_size=len(before),mean_return=ret.mean().item(),
                parameter_delta_l2=delta,logit_delta_max=(after-before).abs().max().item(),
                changed_greedy_samples=int((after.argmax(-1)!=before.argmax(-1)).sum()),
                grad_max=max(grads),device=str(t.device),cuda=torch.cuda.get_device_name(),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())


def train(out,stage):
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    net=shared.load_net(RUNS/"E21-F00/initial.pt").cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    rng=np.random.default_rng(SEED)
    groups=defaultdict(list)
    for case in shared.bank("train"):groups[case[0]].append(case)
    if stage=="first":
        iterations=range(1,2)
    else:
        assert shared.digest(out/"first.pt")==json.loads((out/"first.json").read_text())["sha256"]
        saved=torch.load(out/"first.pt",weights_only=True)
        net.load_state_dict(saved["net"]);opt.load_state_dict(saved["opt"])
        rng.bit_generator.state=saved["maps_rng"]
        torch.cuda.set_rng_state(saved["cuda_rng"])
        iterations=range(2,25)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for u in iterations:
            batch=[group[i] for _,group in sorted(groups.items()) for i in rng.choice(len(group),2,replace=False)]
            start=time.monotonic();torch.cuda.reset_peak_memory_stats()
            data=shared.episode_batch(batch,net,pool,int(rng.integers(2**32)),out/"train.jsonl",u)
            report=update(net,opt,data);report.update(update=u,seconds=time.monotonic()-start)
            shared.append(out/"updates.jsonl",report)
            print(report,flush=True)
            if not (report["parameter_delta_l2"]>0 and report["logit_delta_max"]>0):
                raise RuntimeError("Missing physical-policy update")
            if report["peak_reserved"]>.5*1024**3:raise RuntimeError("GPU memory threshold exceeded")
            if u==1:
                torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),maps_rng=rng.bit_generator.state,
                                cuda_rng=torch.cuda.get_rng_state()),out/"first.pt")
                shared.save(out/"first.json",dict(sha256=shared.digest(out/"first.pt"),**report))
            if u in CHECKPOINTS:
                path=out/f"u{u}.pt"
                torch.save({k:v.cpu() for k,v in net.state_dict().items()},path)
                shared.save(out/f"u{u}.json",dict(sha256=shared.digest(path)))


def run(phase,stage):
    out=RUNS/phase
    continuing=phase=="E21-F01" and stage=="remaining"
    out.mkdir(parents=True,exist_ok=continuing)
    if continuing:
        (out/"continued.txt").open("x").close()
    deps=[HERE/p for p in ("pilot.py","policy_impl.py","frontier.cpp","frontier.dll","protocol.md")]
    deps+=[SPATIAL/"pilot.py",SPATIAL/"spatial.cpp",shared.E18/"policy.py"]
    deps+=[ROOT/f"maze/{p}.py" for p in ("environment","memory","levels","grid","interface")]
    manifest=dict(code={p.relative_to(ROOT).as_posix():shared.digest(p) for p in deps},
                  python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,
                  banks=shared.HASH,seed=SEED if phase=="E21-F01" else 213409)
    if continuing:assert manifest==json.loads((out/"input.json").read_text())
    else:shared.save(out/"input.json",manifest)
    try:
        torch.manual_seed(manifest["seed"]);torch.set_num_threads(1)
        if phase=="E21-F00":
            net=Actor()
            path=out/"initial.pt";torch.save(net.state_dict(),path)
            result=dict(weights=shared.digest(path),**eval_dev(out/"dev.jsonl",shared.bank("dev"),net))
        elif phase=="E21-F01":
            train(out,stage)
            if stage=="first":return
            result=dict(updates=24)
        elif phase=="E21-F02":
            cases=shared.bank("dev");reports={}
            for u in CHECKPOINTS:
                path=RUNS/"E21-F01"/f"u{u}.pt"
                reports[u]=dict(weights=shared.digest(path),**eval_dev(out/f"u{u}.jsonl",cases,shared.load_net(path)))
            result=dict(selected=max(reports,key=lambda u:reports[u]["success"]),results=reports)
        else:
            u=json.loads((RUNS/"E21-F02/summary.json").read_text())["selected"]
            path=RUNS/"E21-F01"/f"u{u}.pt"
            result=dict(selected=u,weights=shared.digest(path),
                        **eval_dev(out/"dev.jsonl",shared.bank("dev"),shared.load_net(path),False))
        shared.save(out/"summary.json",result)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=["E21-F00","E21-F01","E21-F02","E21-F03"])
    cli.add_argument("--stage",choices=["first","remaining"])
    args=cli.parse_args()
    if (args.phase=="E21-F01")!=(args.stage is not None):cli.error("--stage is required only for E21-F01")
    run(args.phase,args.stage)
