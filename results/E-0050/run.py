"""Pre-registered full dev comparisons and native T01 REINFORCE."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

from common import (DIP,DEV,TRAIN,RUNS,environment,BlindView,MOVES,Status,bank,sha,write,append,start,
                    gpu,gpu_report,pack)
from policy_impl import load_policy, Actor
from maze.grid import wave
import numpy as np
import torch
from torch.nn import functional as F


def play(row,actor,seed=None):
    rng=np.random.default_rng(seed) if seed is not None else None
    env=environment(row)
    decisions=[]
    moves=[]
    changes=[]
    services=[]
    positions={env.position}
    blocked=0
    proposals=swaps=0
    gate=actor.net.gate.detach().numpy()
    while env.status is Status.RUNNING:
        view=BlindView.observe(env.view)
        base,proposal,x=actor.inputs(view)
        action=base
        if proposal!=base:
            proposals+=1
            z=float(x@gate)
            choose=z>0 if rng is None else rng.random()<1/(1+np.exp(-z))
            if choose:
                action=proposal;swaps+=1
                if rng is None:
                    changes.append([env.steps,*env.position,base,proposal,round(float(x[1]),4)])
            if rng is not None:
                decisions.append(dict(t=env.steps,x=x.tolist(),base=base,other=proposal,choice=int(choose)))
        moves.append(str(action))
        f0,r0=env.refuels,env.repairs
        env.step(MOVES[action])
        blocked+=not env.moved
        positions.add(env.position)
        if (env.refuels,env.repairs)!=(f0,r0):
            services.append([env.steps,"F" if env.refuels>f0 else "R"])
    record=dict(name=row["name"],family=row["family"],status=env.status.name,
                steps=env.steps,success=int(env.status is Status.SUCCESS),moves="".join(moves),
                refuels=env.refuels,repairs=env.repairs,proposals=proposals,switches=swaps,
                service_events=services,changed_moves=changes,unique_positions=len(positions),blocked=blocked)
    return record,decisions,env


def reward(env):
    dist={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
    d0=dist[env.level.start]; de=dist[env.position]
    return (float(env.status is Status.SUCCESS)+.1*np.clip((d0-de)/max(1,d0),-1,1)
            -.001*min(env.steps,150)),d0,de


def cpu_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def dev_one(job):
    row,weights=job
    actor=load_policy(weights)
    with torch.inference_mode():
        return play(row,actor)[0]


def dev(runid,weights):
    rows=bank(DEV)
    assert len(rows)==len({r["name"] for r in rows})==100
    out=start(runid,dict(bank=sha(DEV),weights=sha(weights),mode="deterministic",threads=1))
    records=[]
    with ProcessPoolExecutor(max_workers=2,initializer=cpu_worker) as pool:
        for record in pool.map(dev_one,[(r,weights) for r in rows],chunksize=1):
            append(out/"outcomes.jsonl",record)
            records.append(record)
    counts=Counter(r["status"] for r in records)
    by_family={f:sum(r["success"] for r in records if r["family"]==f) for f in sorted({r["family"] for r in records})}
    result=dict(run=runid,success=counts["SUCCESS"],status=counts,by_family=by_family,
                success_steps=sum(r["steps"] for r in records if r["success"]),
                proposals=sum(r["proposals"] for r in records),switches=sum(r["switches"] for r in records),
                outcomes=sha(out/"outcomes.jsonl"),weights=sha(weights))
    if runid=="FR00":
        ref=DIP/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
        assert sha(ref)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
        originals={r["name"]:r for r in map(json.loads,ref.read_bytes().splitlines())}
        mismatch=[r["name"] for r in records if any(r[k]!=originals[r["name"]][k]
                  for k in ("moves","status","steps","refuels","repairs"))]
        write(out/"base-verification.json",dict(source=sha(ref),mismatch=mismatch,matches=100-len(mismatch)))
        assert not mismatch
    write(out/"result.json",result);print(json.dumps(result),flush=True)
    return result


def pair_one(job):
    row,weights,gate,seed=job
    actor=load_policy(weights)
    actor.net.gate.data.copy_(torch.tensor(gate))
    with torch.inference_mode():
        before,_,env=play(row,Actor(actor.net,"base"))
        rbase,d0,de=reward(env);before.update(reward=rbase,d0=d0,de=de)
        after,decisions,env=play(row,actor,seed=seed)
        rafter,d0,de=reward(env);after.update(reward=rafter,d0=d0,de=de)
    return dict(name=row["name"],seed=int(seed),baseline=before,stochastic=after,decisions=decisions,
                advantage=rafter-rbase)


def rl():
    weights=RUNS/"FR01PT/recursive.pt"
    meta=json.loads((weights.parent/"result.json").read_bytes())
    assert meta["weights"][weights.name]==sha(weights)
    out=start("FR03PT",dict(seed=50003,batches=12,size=6,lr=.025,weights=sha(weights)))
    rows={r["name"]:r for r in bank(TRAIN)}
    names=json.loads((RUNS/"FR01D/split.json").read_bytes())["fit"]
    rng=np.random.default_rng(50003)
    names=list(rng.choice(names,72,replace=False))
    seeds=rng.integers(10**9,size=72)
    write(out/"selection.json",dict(names=names,seeds=seeds.tolist()))
    device=gpu()
    actor=load_policy(weights)
    gate=torch.nn.Parameter(actor.net.gate.detach().to(device).clone())
    opt=torch.optim.Adam([gate],lr=.025)
    pilot=None
    with ProcessPoolExecutor(max_workers=2,initializer=cpu_worker) as pool:
        for b in range(1,13):
            old=gate.detach().clone()
            args=[(rows[names[i]],weights,old.cpu().tolist(),int(seeds[i])) for i in range((b-1)*6,b*6)]
            samples=list(pool.map(pair_one,args))
            opt.zero_grad()
            terms=[];seen=[]
            for sample in samples:
                append(out/"pairs.jsonl",dict(batch=b,**sample))
                if not sample["decisions"]:
                    continue
                x=torch.tensor([d["x"] for d in sample["decisions"]],device=device)
                y=torch.tensor([d["choice"] for d in sample["decisions"]],device=device,dtype=torch.float32)
                seen.append(x)
                neglog=F.binary_cross_entropy_with_logits(x@gate,y,reduction="sum")
                terms.append(float(sample["advantage"])*neglog)
            if terms:
                (sum(terms)/6).backward()
                opt.step()
            change=float((gate.detach()-old).abs().max())
            x=torch.cat(seen) if seen else torch.zeros((1,6),device=device)
            dp=float((torch.sigmoid(x@gate.detach())-torch.sigmoid(x@old)).abs().max())
            report=dict(batch=b,gate=gate.detach().cpu().tolist(),parameter_max=change,probability_max=dp,
                        decisions=sum(len(s["decisions"]) for s in samples),advantages=[s["advantage"] for s in samples])
            append(out/"updates.jsonl",report)
            if b<=4 and change>0 and dp>0 and pilot is None:
                pilot=b;write(out/"pilot.json",dict(**report,device=str(device),**gpu_report()))
            if b==4 and pilot is None:
                write(out/"pilot-failure.json",dict(batch=4,reason="no measured physical update"))
                return
            if b in (4,8,12):
                actor.net.gate.data.copy_(gate.detach().cpu())
                pack(out/f"step-{b}.pt",actor.net,"recursive")
            print(f"RL batch {b} pilot={pilot}, dp={dp:.6f}",flush=True)
    write(out/"result.json",dict(pilot=pilot,weights={p.name:sha(p) for p in out.glob("*.pt")},**gpu_report()))


ARMS={"FR00":("FR01PT","base.pt"),"FR02U":("FR01PT","uniform.pt"),
      "FR02M":("FR01PT","myopic.pt"),"FR02R":("FR01PT","recursive.pt"),
      "FR04a":("FR03PT","step-4.pt"),"FR04b":("FR03PT","step-8.pt"),"FR04c":("FR03PT","step-12.pt")}


def main():
    if len(sys.argv)!=2 or sys.argv[1] not in (*ARMS,"FR03PT"):
        raise ValueError("one registered run ID required")
    name=sys.argv[1]
    if name=="FR03PT":
        rl()
    else:
        folder,filename=ARMS[name]
        path=RUNS/folder/filename
        if sha(path)!=json.loads((path.parent/"result.json").read_bytes())["weights"][filename]:
            raise ValueError("snapshot hash mismatch")
        dev(name,path)


if __name__=="__main__":
    main()
