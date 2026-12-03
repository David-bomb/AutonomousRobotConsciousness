"""Сопоставленные физические пути до первого F/R; после контакта коэффициенты wave4 фиксированы."""
from collections import Counter
from functools import lru_cache
from importlib import import_module
from itertools import islice
import hashlib
import json
from pathlib import Path
import sys
import time

import first_policy as pol
import numpy as np
from maze.environment import Environment,Status
from maze.grid import destination
from maze.levels import Level
from maze.datasets import geometry

HERE=pol.HERE
ROOT=pol.DIP/"results/E-0016"
INF=10**8
Teacher=import_module("results.RL-2steps.shared.teacher").Teacher
RANGES={"fit":[("data/train.jsonl",0,200),("sequence/spatial/large.jsonl",2800,3000)],
        "pick":[("sequence/spatial/large.jsonl",4000,4100)],
        "hold":[("sequence/train.jsonl",1400,1600),("sequence/train.jsonl",1200,1400)]}
FIT_LIMIT=192


def save(p,obj):
    raw=json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n"
    if p.exists():
        assert p.read_bytes()==raw,p
    else:
        tmp=p.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.rename(p)


def bank(split):
    rows=[]
    for name,lo,hi in RANGES[split]:
        with (ROOT/name).open("rb") as f:
            rows.extend(json.loads(line) for line in islice(f,lo,hi))
    assert len(rows)==len({r["geometry"] for r in rows})
    assert all(r["geometry"]==geometry(tuple(r["grid"])) for r in rows)
    if split=="hold":
        from lineage import choose_hold
        rows=choose_hold(rows)
    # Alternate difficulty to avoid a partial batch dominated by H1.
    ordered=sorted(rows,key=lambda r:(r["name"].split("-")[-1],r["tier"],r["name"]))
    return ordered[:FIT_LIMIT] if split=="fit" else ordered


def level(row):
    return Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))


def alternatives(t,e):
    best={}
    for endpoint,symbol in t.sites.items():
        if symbol not in "FR":
            continue
        for parity in (0,1):
            d=t.legs[endpoint].get((e.position,parity))
            if d is None or d==0:
                continue
            f=100 if symbol=="F" else e.fuel-d
            h=100 if symbol=="R" else e.health-(e.steps%2+d)//2
            eligible=d<=min(e.fuel,2*e.health-e.steps%2)
            rem=t.remaining(endpoint,f,h,e.steps+d) if eligible else INF
            total=d+rem if e.steps+d+rem<=e.limit else INF
            choice=(total,d,endpoint)
            if choice<best.get(symbol,(INF+1,INF+1,())):
                best[symbol]=choice
    return best


def route(t,e,choice):
    _,n,goal=choice
    p=e.position
    out=[]
    while n:
        for a,move in enumerate(pol.MOVES):
            q=destination(e.level.grid,p,move)
            if q is None:
                continue
            if n==1 and q==goal or (q not in t.sites and t.legs[goal].get((q,(n-1)%2))==n-1):
                break
        else:
            raise AssertionError((p,goal,n))
        out.append(a)
        p=q
        n-=1
    assert p==goal
    return out


def state_label(t,e):
    scores=t.scores(e)
    valid=scores<INF
    grades=t.gradients(e)==0
    choices=alternatives(t,e)
    f,r=[choices.get(s,(INF,0,None))[0] for s in "FR"]
    order=np.array([f<INF,r<INF,1 if f<r else 0 if r<f else .5],np.float32)
    best=valid&(scores==scores.min())
    return np.column_stack([valid,best,grades]).astype(np.float32),order


def trip(lvl,t,kind,samples,predictor=None,config=None,controller=None):
    e=Environment(lvl,health_period=2)
    suffix=0
    pair=(None,None)
    first={}
    actions=bytearray()
    changed=0
    if kind in ("F","R"):
        choice=alternatives(t,e).get(kind)
        if choice is None:
            return dict(outcome="NO_CONTACT_PATH",forced=kind,first={},teacher_viable=False,steps=0)
        prefix=route(t,e,choice)
    else:
        choice=None
        prefix=[]
    while e.status is Status.RUNNING:
        v=e.view
        if samples is not None and not first and pol.active(v) and (v,pair) not in samples:
            x,mask,*_=pol.inputs(v,pair)
            y,target=state_label(t,e)
            samples[v,pair]=(x,mask,y,target,int(pol.baseline(v,pair).argmax()))
        if e.steps<len(prefix):
            a=prefix[e.steps]
        else:
            base=pol.baseline(v,pair)
            a=int(base.argmax())
            if controller is not None:
                observed=controller.scores(v)
                if first:
                    assert np.array_equal(observed,base)
                    suffix+=1
                b=int(observed.argmax())
                changed+=int(a!=b)
                a=b
            elif predictor is not None and not first and pol.active(v):
                alt=pol.adjusted(v,pair,predictor(v,pair),config)
                b=int(alt.argmax())
                changed+=int(a!=b)
                a=b
            elif first:
                assert max(pol.coverage(v.memory))==9
                suffix+=1
        pair=v.fuel_distance,v.repair_distance
        e.step(pol.MOVES[a])
        actions.append(a)
        c=lvl.grid[e.position[1]][e.position[0]]
        if e.moved and c in "FR" and c not in first:
            first[c]=dict(step=e.steps,fuel=e.fuel,health=e.health)
            if len(first)==1 and kind in "FR" and len(kind)==1:
                assert c==kind
    return dict(outcome=e.status.name,steps=e.steps,first=first,refuels=e.refuels,repairs=e.repairs,
        terminal=[*e.position,e.fuel,e.health],changed=changed,unchanged_after_service=suffix,
        teacher_viable=choice[0]<INF if choice else None,forced_length=choice[1] if choice else None,
        actions=actions.hex(),actions_sha256=hashlib.sha256(actions).hexdigest())


def experiment(split,configs=None,net=None):
    rows=bank(split)
    folder=HERE/split
    folder.mkdir(exist_ok=True)
    if split=="fit":
        (HERE/"samples").mkdir(exist_ok=True)
    save(HERE/("fit-used-bank.json" if split=="fit" else split+"-bank.json"),dict(ranges=RANGES[split],maps=[dict(name=r["name"],geometry=r["geometry"],
                        fuel=r["fuel"],health=r["health"],tier=r["tier"]) for r in rows]))
    started=time.monotonic()
    for i,row in enumerate(rows,1):
        path=folder/(row["name"]+".json")
        if path.is_file():
            continue
        lvl=level(row)
        t=Teacher(lvl)
        samples={} if split=="fit" else None
        record={k:trip(lvl,t,k,samples) for k in ("base","F","R")}
        if samples is not None:
            values=list(samples.values())
            if values:
                x,m,y,o,a=zip(*values)
                np.savez_compressed(HERE/"samples"/(row["name"]+".npz"),x=np.asarray(x,dtype=np.float16),
                                    m=np.asarray(m),y=np.asarray(y,np.int8),o=np.asarray(o,np.float32),a=np.asarray(a,np.int8))
        start_order=None
        if configs:
            predictor=lru_cache(maxsize=4096)(lambda v,pair:pol.predict(net,v,pair))
            start=Environment(lvl,health_period=2).view
            if pol.active(start):
                start_order=predictor(start,(None,None))[1].tolist()
            for index,config in configs.items():
                controller=pol.load((HERE/"frozen.pt").read_bytes()) if split=="hold" else None
                record[index]=trip(lvl,t,"policy",None,predictor,config,controller)
            predictor.cache_clear()
        item=dict(id=row["name"],tier=row["tier"],geometry=row["geometry"],arms=record)
        if configs:
            item["initial_order_estimate"]=start_order
        save(path,item)
        pol.baseline.cache_clear()
        pol.inputs.cache_clear()
        pol.active.cache_clear()
        if i%20==0 or i==1:
            print(f"{split} {i}/{len(rows)} {time.monotonic()-started:.1f}s",flush=True)


if __name__=="__main__":
    experiment("fit")
