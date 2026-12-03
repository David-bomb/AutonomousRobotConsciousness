from pathlib import Path
from common import HERE,RUN,env,Status,step,q9,sha,write,read
from controller import Controller,CONFIG
from collections import Counter
from functools import lru_cache
import hashlib
import json
import sys

def rollout(row,modes,ctrl):
    e=env(row);routes={};chosen={};pending=list(modes)
    @lru_cache(maxsize=12000)
    def decisions(v,previous):
        return ctrl.decisions(v,previous,q9(v,previous),modes)
    while pending:
        e.reset();leader=pending[0];same=set(pending);actions=[];events=[];services=[];previous=(None,None)
        while e.status is Status.RUNNING:
            view=e.view
            ds=decisions(view,previous);a=ds[leader];same={m for m in same if ds[m]==a}
            actions.append(str(a));p=previous;previous=step(e,a)
            if a!=ds["wave9"]:
                fields=ctrl.estimates(view,p);assert fields is not None
                events.append(dict(step=e.steps,position=view.position,stock=[view.fuel,view.health],gauge=previous,
                    previous=p,wave9=ds["wave9"],chosen=a,observed_next=[e.view.fuel_distance,e.view.repair_distance],
                    prior_deviation=bool(events),support={k:v[1] for k,v in fields.items()}))
            x,y=e.position;s=e.level.grid[y][x]
            if s in "FR":services.append([e.steps,s])
        path="".join(actions);key=hashlib.sha256(path.encode()).hexdigest()
        assert leader in same and key not in routes
        routes[key]=dict(actions=path,outcome=e.status.name,steps=e.steps,end=[e.position,e.fuel,e.health],
                         first=services[0] if services else None,both=len({s for _,s in services})==2,events=events)
        for m in same:chosen[m]=key
        pending=[m for m in pending if m not in same]
    return dict(name=row["name"],geometry=row["geometry"],native=[row["fuel"],row["health"]],chosen=chosen,routes=routes)

def summary(records,modes):
    counts={};pairs={};changes={}
    for name in modes:
        out=Counter();first=Counter();changes[name]=[];both=steps=events=0
        for r in records:
            key=r["chosen"][name];trip=r["routes"][key];base=r["routes"][r["chosen"]["wave9"]]
            out[trip["outcome"]]+=1;first[trip["first"][1] if trip["first"] else "none"]+=1;both+=trip["both"];steps+=trip["steps"]
            events+=len(trip["events"])
            if trip["actions"]!=base["actions"]:
                ix=next(i for i,(a,b) in enumerate(zip(trip["actions"],base["actions"])) if a!=b)
                assert trip["events"][0]["step"]==ix+1
                changes[name].append(dict(name=r["name"],geometry=r["geometry"],baseline=base["outcome"],outcome=trip["outcome"],first=trip["events"][0]))
        counts[name]=dict(outcomes=out,first=first,both=both,steps=steps,interventions=events,changed=len(changes[name]))
    for left in modes:
        for right in modes:
            if left==right:continue
            win=[];loss=[]
            for r in records:
                a,b=(r["routes"][r["chosen"][n]]["outcome"]=="SUCCESS" for n in (left,right))
                if a!=b:(win if a else loss).append(r["name"])
            pairs[left+"|"+right]=dict(gains=win,losses=loss)
    return dict(modes=counts,pairs=pairs,changes=changes,geometries=len(records),routes=sum(len(r["routes"]) for r in records))

def main(stage):
    assert stage in ("pick","hold-1","hold-2")
    lock=read(HERE/("pick-lock.json" if stage=="pick" else "freeze.json"))
    assert all(sha(HERE/key)==value for key,value in lock["files"].items())
    assert all(sha(Path(key))==value for key,value in lock["parents"].items())
    modes=lock["modes"];ctrl=Controller(modes[1]);records=[]
    bank=HERE/(stage+".jsonl");assert sha(bank)==read(HERE/"banks.json")["banks"][stage]["sha"]
    for line in bank.read_bytes().splitlines():
        row=json.loads(line);p=HERE/("trips-"+stage)/(row["name"]+".json")
        if not p.exists():write(p,rollout(row,modes,ctrl))
        rec=read(p);assert set(rec["chosen"])==set(modes);records.append(rec)
        if len(records)%10==0:print(stage,len(records),flush=True)
    result=summary(records,modes);write(HERE/(stage+"-summary.json"),result)
    print(stage,{m:k["outcomes"].get("SUCCESS",0) for m,k in result["modes"].items()},flush=True)
if __name__=="__main__":main(sys.argv[1])
