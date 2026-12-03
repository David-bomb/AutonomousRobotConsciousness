"""Independent replay of the original W9, the public grammar, and every stop rule."""
from functools import lru_cache
from collections import Counter
import sys
import time,msvcrt
from contextlib import contextmanager
import numpy as np
from common import HERE,rows,env,step,Status,grammar,walk,gate,legal,read,write,sha,snapshot
LIMIT={"w9":0,"one":1,"two":2,"four":4,"eight":8,"to_f":10**9,"to_service":10**9}
@lru_cache(5000)
def original(v,old):return int(grammar.parent().adjust(v,old).argmax())
@lru_cache(5000)
def action(v,old):
    if not v.fuel_distance or None in old or not v.moved:return original(v,old)
    feats,votes,mask=walk.inputs(v,old);mask=np.asarray(mask,bool)&(votes[:,0]>0)
    if not mask.any():return original(v,old)
    coef,mean,scale=grammar.ranker();stats=grammar.effects(v,old)
    x=grammar.augmented(stats,feats);z=((x-mean)/scale).clip(-8,8).dot(coef[:-1])+coef[-1]
    return int(np.where(mask,z,-np.inf).argmax())
def initial(row):
    e=env(row);old=(None,None);steps=[]
    while e.status is Status.RUNNING and len(steps)<64:
        v=e.view;a=original(v,old)
        if None not in old and v.moved and 1<=v.fuel_distance<=24 and gate(v,3,True) and len(legal(v))>=2:
            b=action(v,old)
            if b!=a:return list(steps),v,old,a,b
        old=step(e,a);steps.append(a);x,y=e.position
        if e.level.grid[y][x]=="F":break
    return None
def check(row,z):
    original.cache_clear();action.cache_clear();c=Counter();entry=initial(row)
    assert (entry is None)==(z["event"] is None);c["geometry"]+=1
    if entry is None:return c
    steps,v,old,a,b=entry;ev=z["event"];assert steps==list(map(int,ev["prefix"])) and list(old)==ev["previous"] and (a,b)==(ev["own"],ev["alternative"])
    start=len(steps);c["branches"]+=1
    for h,tr in z["trips"].items():
        modes=[m for m,hh in z["chosen"].items() if hh==h];e=env(row);old=(None,None);stop_f=stop_r=False
        for t,ch in enumerate(tr["actions"]):
            v=e.view;own=original(v,old)
            for m in modes:
                on=(start<=t<start+LIMIT[m] and not stop_f and not(m=="to_service" and stop_r))
                expected=action(v,old) if on else own
                assert expected==int(ch),(row["name"],m,t,expected,ch)
                c["arm_decisions"]+=1;c["active_mode_decisions"]+=on
            old=step(e,int(ch));x,y=e.position;mark=e.level.grid[y][x]
            if t>=start:stop_f|=mark=="F";stop_r|=mark=="R"
            c["unique_route_steps"]+=1
        assert e.status.name==tr["status"];c["distinct_routes"]+=1;c["arm_episodes"]+=len(modes)
    return c
@contextmanager
def stage_lock(i):
    p=HERE/f"behavior-{i}.lock"
    with p.open("a+b") as f:
        if not p.stat().st_size:f.write(b"x");f.flush()
        while True:
            try:
                f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError:time.sleep(.5)
        try:yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def main(stages):
    for i in stages:
        with stage_lock(i):verify_stage(i)
def verify_stage(i):
    if (HERE/f"behavior-{i}.json").exists():return
    count=Counter();manifest=[]
    for row in rows(i):
        src=HERE/f"options-{i}"/(row["name"]+".json");dest=HERE/f"behavior-{i}"/(row["name"]+".json")
        h=sha(src)
        if not dest.exists():write(dest,dict(source=h,counts=check(row,read(src))))
        rec=read(dest);assert rec["source"]==h;count.update(rec["counts"]);manifest.append([row["geometry"],sha(dest)])
    write(HERE/f"behavior-{i}.json",dict(counts=count,records=manifest));print("original decisions",i,count,flush=True)
if __name__=="__main__":main(map(int,sys.argv[1:]))
