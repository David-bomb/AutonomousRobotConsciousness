"""Measure physical terminal regrets at late, partially observed training forks."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

import torch

from clone_wave4 import HERE, MOVES, SOURCE, env_for
from global_atlas import parent
from grouped_search import clone
from maze.environment import Status
from maze.grid import destination
from release_phase import fields
from runtime import late

teacher = import_module("results.RL-2steps.shared.teacher")
output = HERE / "late-opportunity-data"


def pressure(v):
    return min(v.fuel-v.fuel_distance, 2*v.health-1-v.repair_distance)


def advance(env, action):
    v=env.view
    env.step(MOVES[action])
    return v.fuel_distance, v.repair_distance


def follow(env, pair, first=None):
    actions=bytearray()
    if first is not None:
        pair=advance(env,first)
        actions.append(first)
    while env.status==Status.RUNNING:
        a=int(parent().adjust(env.view,pair).argmax())
        pair=advance(env,a)
        actions.append(a)
    return dict(actions=actions.hex(),outcome=env.status.name)


def prefix(initial, actions, t):
    env=clone(initial)
    pair=None,None
    for a in actions[:t]:
        pair=advance(env,a)
    return env,pair


def first_loss(initial, actions):
    oracle=teacher.Teacher(initial.level)
    def viable(t):
        env,_=prefix(initial,actions,t)
        return env.status==Status.RUNNING and min(oracle.scores(env))<teacher.INF
    if not viable(0):
        return None
    left,right=0,len(actions)
    while left+1<right:
        mid=(left+right)//2
        if viable(mid):left=mid
        else:right=mid
    env,_=prefix(initial,actions,left)
    assert oracle.scores(env)[actions[left]]>=teacher.INF
    return left


def forks(initial, actions, cutoff, success):
    env=clone(initial)
    options=[]
    for t,a in enumerate(actions[:cutoff+1]):
        v=env.view
        if env.refuels or env.repairs:
            legal=[i for i,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None]
            if len(legal)>1 and late().decide(v) is not None:
                if not success or not fields(v,False)[1][0]:
                    options.append((t,v.position,pressure(v),legal))
        advance(env,a)
    if not success:
        ordered=reversed(options)
    else:
        by_risk=sorted(options,key=lambda opt:(opt[2]<0,abs(opt[2]),opt[0]))
        ordered=([by_risk[0]]+options) if by_risk else []
    chosen=[]
    for opt in ordered:
        if any(other[1]==opt[1] or (success and abs(other[0]-opt[0])<4) for other in chosen):
            continue
        chosen.append(opt)
        if len(chosen)==(2 if success else 3):break
    return chosen


def collect(index,row):
    initial=env_for(row)
    base=follow(clone(initial),(None,None))
    actions=bytes.fromhex(base["actions"])
    success=base["outcome"]=="SUCCESS"
    cutoff=None if success else first_loss(initial,actions)
    chosen=[]
    if success and index%4==0:
        chosen=forks(initial,actions,len(actions)-1,True)
    elif cutoff is not None:
        chosen=forks(initial,actions,cutoff,False)
    alternatives=[]
    for t,pos,slack,legal in chosen:
        env,pair=prefix(initial,actions,t)
        results={a:follow(clone(env),pair,a) if a!=actions[t] else
                 dict(actions=actions[t:].hex(),outcome=base["outcome"]) for a in legal}
        alternatives.append(dict(step=t,position=pos,pressure=slack,chosen=actions[t],branches=results))
    return dict(index=index,geometry=row["geometry"],base=base,first_irreversible=cutoff,forks=alternatives)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("start",type=int)
    ap.add_argument("end",type=int)
    args=ap.parse_args()
    assert 0<=args.start<args.end<=600
    plan=HERE.parent/"late-opportunity-plan.json"
    spec=json.loads(plan.read_bytes())
    from global_atlas import ROOT
    assert sha256((ROOT/"results/RL90-2steps/wave9/seal.json").read_bytes()).hexdigest()==spec["parent"]
    torch.set_num_threads(1)
    output.mkdir(exist_ok=True)
    fingerprint=sha256(plan.read_bytes()+Path(__file__).read_bytes()).hexdigest()
    raw=SOURCE.read_bytes().splitlines()
    for i in range(args.start,args.end):
        path=output/f"{i:05}.json"
        if path.exists():
            assert json.loads(path.read_bytes())["fingerprint"]==fingerprint
            continue
        result=collect(i,json.loads(raw[i]))
        result["fingerprint"]=fingerprint
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(result,separators=(",",":")),encoding="utf8")
        tmp.replace(path)
        if (i+1-args.start)%30==0:print(i+1,flush=True)
