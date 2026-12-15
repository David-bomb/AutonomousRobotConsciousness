"""Common evaluator/collector: one public BlindView per native step and terminal-only training reward."""
from functools import lru_cache
import numpy as np
from actor61 import MOVES, BlindView, load_policy
from common61 import Status, allowed_bank, env_for, record, sha
from maze.grid import wave
import torch


@lru_cache(maxsize=1)
def net_from(path):
    policy=load_policy(path)
    return policy.net


def episode(job):
    row,weights,serial,seed=job
    from actor61 import Policy
    env=env_for(row);actor=Policy(net_from(weights))
    rng=np.random.default_rng([seed,serial]) if seed is not None else None
    moves=[];items=[];oldp=[]
    while env.status is Status.RUNNING:
        obs=BlindView.observe(env.view)
        data,lp=actor.calculate(obs)
        if rng is None:a=int(lp.argmax())
        else:
            probs=np.exp(lp.astype(np.float64));probs/=probs.sum()
            a=int(rng.choice(8,p=probs))
            items.append(data);oldp.append(float(np.log(probs[a])))
        moves.append(str(a));env.step(MOVES[a])
    row_out=dict(name=row["name"],family=row["family"],serial=serial,steps=env.steps,status=env.status.name,
            success=int(env.status is Status.SUCCESS),refuels=env.refuels,repairs=env.repairs,moves="".join(moves))
    if rng is not None:
        d={p:v for p,v,_ in wave(env.level.grid,[env.level.goal])}
        start,end=d[env.level.start],d[env.position]
        row_out.update(start_length=start,end_length=end,reward=row_out["success"]+
              .15*float(np.clip((start-end)/max(1,start),-1,1))-.001*min(env.steps,150))
    return row_out,items,np.asarray(oldp,np.float32)


def evaluate(pool,out,tag,weights):
    from collections import Counter
    rows=allowed_bank("dev");summary=[]
    for row,_,_ in pool.imap_unordered(episode,[(r,weights,i,None) for i,r in enumerate(rows)]):
        record(out/f"{tag}.jsonl",row);summary.append(row)
    result=dict(tag=tag,weight=sha(weights),score=sum(r["success"] for r in summary),
              success_steps=sum(r["steps"] for r in summary if r["success"]),commands=sum(r["steps"] for r in summary),
              families=Counter(r["family"] for r in summary if r["success"]),stops=Counter(r["status"] for r in summary))
    from common61 import write
    write(out/f"{tag}-score.json",result)
    return result
