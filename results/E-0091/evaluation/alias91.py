"""Две штатно достижимые истории с равными девятью полями BlindView."""
from collections import Counter
from copy import deepcopy
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
BANK_SHA="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]
from maze.environment import Environment, Status
from maze.levels import Level
from policy import BlindView, MOVES


def projection(view):
    row={f.name:getattr(view,f.name) for f in fields(view)}
    row["last_move"]=None if view.last_move is None else MOVES.index(view.last_move)
    return row


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native(row):
    text="\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])
    return Environment(Level.parse(text))


def history(row,a,n):
    env=native(row)
    for _ in range(n):
        env.step(MOVES[a])
    return env


def resource_record(env):
    reward=int(env.status is Status.SUCCESS)-0.001
    return dict(steps=env.steps,fuel=env.fuel,health=env.health,status=env.status.name,
                position=env.position,success=int(env.status is Status.SUCCESS),
                refuels=env.refuels,repairs=env.repairs,reward=reward,
                done=env.status is not Status.RUNNING,
                td_if_next_value_one=reward+0.99*int(env.status is Status.RUNNING))


def counterexample(row,a):
    env=native(row)
    first_view=None
    first=last=None
    while env.status is Status.RUNNING:
        if env.moved is False:
            v=BlindView.observe(env.view)
            if first_view is None:
                first_view=v
                first=env.steps
            elif v==first_view:
                last=env.steps
        env.step(MOVES[a])
    if last is None:
        return None
    left=history(row,a,first)
    right=history(row,a,last)
    assert BlindView.observe(left.view)==BlindView.observe(right.view)==first_view
    diffs=[]
    for b,cmd in enumerate(MOVES):
        young=deepcopy(left);old=deepcopy(right)
        young.step(cmd);old.step(cmd)
        if young.status!=old.status:
            diffs.append(dict(action=b,moved=young.moved and old.moved,
                              young=resource_record(young),old=resource_record(old),
                              same_next_view=BlindView.observe(young.view)==BlindView.observe(old.view)))
    if not diffs:
        return None
    choice=next((x for x in diffs if x["moved"]),diffs[0])
    return dict(name=row["name"],direction=a,public=projection(first_view),
                prefix_young=str(a)*first,prefix_old=str(a)*last,
                young_root=resource_record(left),old_root=resource_record(right),
                branch=choice,other_distinguishing_actions=[x["action"] for x in diffs])


def main():
    before=time.perf_counter()
    # Список составляется только по зафиксированному мастер-индексу автора, до запуска.
    cfg=json.loads((HERE/"RV91-A-inputs.json").read_bytes())
    assert sha(BANK)==BANK_SHA
    source_path=BR/cfg["master_path"]
    assert sha(source_path)==cfg["master_sha256"]
    selected=cfg["map_names"]
    assert len(selected)==len(set(selected))==20
    bank={r["name"]:r for r in (json.loads(s) for s in BANK.read_bytes().splitlines())}
    counts=Counter();examples=[];per_map={}
    for name in selected:
        row=bank[name];found=0
        for a,_ in enumerate(MOVES):
            result=counterexample(row,a)
            counts["rays"]+=1
            if result is not None:
                counts["alias_pairs"]+=1
                found+=1
                if len(examples)<2:
                    examples.append(result)
            if time.perf_counter()-before>=120:
                raise TimeoutError("registered CPU limit")
        per_map[name]=found
    out=dict(counts=dict(counts),maps=per_map,examples=examples,seconds=time.perf_counter()-before,
             input_sha256=sha(HERE/"RV91-A-inputs.json"))
    with (HERE/"RV91-A.json").open("x",encoding="utf-8") as f:
        json.dump(out,f,indent=2,ensure_ascii=False)
    print(dict(counts),len(examples),out["seconds"])
if __name__=="__main__":
    main()

