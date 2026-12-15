"""Separate training-diagnostics bank. Spend actual simulator steps at A or first contact."""
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import sys
import time
import zipfile
import numpy as np
from analyze import board,replay
import arrival_policy as pol
from banks import HERE,SOURCE,put,sha
from collect import level,prepare,native
from maze.environment import Environment,Status
import ctypes as ct


def maps():
    with SOURCE.open("rb") as s:return [json.loads(line) for line in islice(s,11800,11900)]


def register():
    data=maps();ids={r["geometry"] for r in data}
    reg=json.loads((HERE/"registration.json").read_bytes())
    other=[*reg["splits"].values(),json.loads((HERE/"calibration-register.json").read_bytes())]
    assert len(ids)==100 and all(not ids&{r["geometry"] for r in v["maps"]} for v in other)
    put(HERE/"delay-register.json",dict(interval=[11800,11900],source_sha256=reg["source_sha256"],
        geometry_sha256=sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        method="Use the first observable blocked movement at A or at initial service contact. Each physical bump must leave position and service counts unchanged. A missing blocked action or missing service opportunity is reported explicitly.",
        maps=[{k:r[k] for k in ("name","geometry","tier","fuel","health")} for r in data]))


def can_finish(e):
    if e.status is not Status.RUNNING:return e.status is Status.SUCCESS
    cost=np.empty((8,5),np.int16);w=len(e.level.grid[0])
    native.finish(e.position[0]+w*e.position[1],e.fuel,e.health,e.steps,cost)
    return bool((cost<9999).any())


def drive(l,frozen,when,delay):
    e=Environment(l,health_period=2);pair=(None,None)
    ctrl=pol.load(frozen) if frozen is not None else None
    block=None;event=None;acts=bytearray();first={}
    while e.status is Status.RUNNING:
        v=e.view
        ordinary=(ctrl.scores(v) if ctrl is not None else pol.reference(v,pair))
        if event is None and (when=="pre" or when=="post" and first):
            available=np.flatnonzero(~pol.observation(v,pair)[1])
            block=int(available[0]) if len(available) else None
            event=dict(step=e.steps,position=list(e.position),before=[e.fuel,e.health],spent=0,
                 kind="applied" if block is not None else "no_stationary_action",reachable_before=can_finish(e),
                 first_type=min(first,key=lambda k:first[k]["step"],default=None))
        active=event is not None and block is not None and event["spent"]<delay
        a=block if active else int(ordinary.argmax())
        pair=(v.fuel_distance,v.repair_distance)
        old=e.position,e.refuels,e.repairs
        acts.append(a);e.step(pol.MOVES[a])
        if active:
            assert old==(e.position,e.refuels,e.repairs) and not e.moved
            event["spent"]+=1;event["after"]=[e.fuel,e.health]
            if e.status is not Status.RUNNING or event["spent"]==delay:event["reachable_after"]=can_finish(e)
        x,y=e.position;c=l.grid[y][x]
        if e.moved and c in "FR":first.setdefault(c,dict(step=e.steps,position=[x,y],fuel=e.fuel,health=e.health))
    if event is None and when=="post":event={"kind":"never_reached_service","spent":0}
    return dict(outcome=e.status.name,first=first,steps=e.steps,actions=acts.hex(),terminal=[*e.position,e.fuel,e.health],
                refuels=e.refuels,repairs=e.repairs,intervention=event)


def main():
    native.finish.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int16)]
    frozen=(HERE/"frozen.pt").read_bytes();freeze=json.loads((HERE/"freeze.json").read_bytes())
    assert sha(HERE/"frozen.pt")==freeze["weight_sha256"]
    out=HERE/"delay-episodes";out.mkdir(exist_ok=True);all_rows=maps();t=time.monotonic()
    for i,row in enumerate(all_rows,1):
        f=out/(row["name"]+".json")
        if f.exists():continue
        l=level(row);prepare(l);arms={}
        for ref,comp in (("fuel-strict",None),("candidate",frozen)):
            arms[ref]={"zero":drive(l,comp,"none",0)}
            for when in ("pre","post"):
                for k in (2,4):arms[ref][when+str(k)]=drive(l,comp,when,k)
        put(f,dict(name=row["name"],geometry=row["geometry"],arms=arms))
        pol.observation.cache_clear();pol.reference.cache_clear();pol.previous.baseline.cache_clear();pol.previous.inputs.cache_clear()
        if i%20==0 or i==1:print("physical delays",i,round(time.monotonic()-t,1),flush=True)


def report():
    table={};actions=episodes=0
    archive=HERE/"delay-episodes.zip"
    if not archive.is_file():
        files=sorted((HERE/"delay-episodes").glob("*.json"));assert len(files)==100
        with zipfile.ZipFile(archive.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
            for f in files:
                entry=zipfile.ZipInfo(f.name,(2026,1,1,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(entry,f.read_bytes())
        archive.with_suffix(".tmp").rename(archive)
    with zipfile.ZipFile(archive) as z:
        for row in maps():
            r=json.loads(z.read(row["name"]+".json"));assert r["geometry"]==row["geometry"]
            b=board(row)
            for ref,arms in r["arms"].items():
                original=arms["zero"];baseline=original["outcome"]=="SUCCESS"
                for key,tr in arms.items():
                    hist=replay(row,b,tr);episodes+=1;actions+=len(hist)
                    tag=ref+"/"+key;c=table.setdefault(tag,Counter());win=tr["outcome"]=="SUCCESS"
                    c["success"]+=int(win);c["gain_vs_zero"]+=int(win and not baseline);c["loss_vs_zero"]+=int(baseline and not win)
                    event=tr["intervention"]
                    if event:
                        c[event["kind"]]+=1
                        if event["kind"]=="applied":
                            t=event["step"];n=event["spent"];q=hist[t][0]
                            assert all(hist[i][0]==q for i in range(t,min(t+n+1,len(hist))))
                            if t+n<len(hist):assert hist[t+n][1:3]==tuple(event["after"])
                            assert event["before"][0]-event["after"][0]==n
                            c["oracle_possible_after"]+=int(event["reachable_after"])
                            c["oracle_possible_before"]+=int(event["reachable_before"])
                            c["can_finish_to_impossible"]+=int(event["reachable_before"] and not event["reachable_after"])
                    if key!="zero" and event["kind"]!="applied":
                        assert tr["actions"]==original["actions"]
    put(HERE/"delay-results.json",dict(geometries=100,physical_episodes=episodes,actions=actions,archive_sha256=sha(archive),table=table))
    print("delay results",table)


if __name__=="__main__":
    register()
    if "register" not in sys.argv:
        if "report" not in sys.argv:main()
        report()
