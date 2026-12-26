"""Positive W9 controls and paired proposed-world history tests on training maps."""
import json,sys,time
from collections import Counter
import numpy as np
from common import HERE,FRESH,LAB,RUN,MOVES,Status,env,step,w9,legal,sha,write,read,snapshot,digest,proposals,importlib
from history import Footprint,evaluate,make_world
route=importlib.import_module("results.RL90-2steps.inpainting.conditioned-layouts.worlds")
INF=16000

def rows_for(lane,n):
    chunks=sorted(FRESH.glob("train-*.jsonl"))
    rows=[r for p in chunks for r in map(json.loads,p.read_bytes().splitlines()) if int(digest(("inpaint-split|"+r["geometry"]).encode())[:8],16)%10!=0]
    order=sorted(rows,key=lambda r:digest(("history-diagnostic-v1|"+r["geometry"]).encode()))
    shift={"pilot":0,"fit":24,"cal":104}.get(lane,136)
    return [r for t in ("H1","H2","H3","H4") for r in [x for x in order if x["tier"]==t][shift:shift+n]]

def fields(flat,v,e=None):
    e=e if e is not None else make_world(flat,v)
    p=v.position;allowed=legal(v);g=[]
    for key in "FR":
        d=e._lengths[key];z=[-9]*8
        for a in allowed:
            dx,dy=MOVES[a].value;z[a]=d[p]-d[(p[0]+dx,p[1]+dy)]
        g.append(z)
    ts=[route.fastest(e.level.grid,p,(v.fuel,v.health),phase).tolist() for phase in (0,1)]
    return dict(gradients=g,times=ts)

def analyze(r,tmax,maximum,when):
    e=env(r);old=(None,None);prefix=[]
    for _ in range(when):
        if e.status is not Status.RUNNING:break
        a=w9(e.view,old);old=step(e,a);prefix.append(a)
    r0=dict(name=r["name"],geometry=r["geometry"],tier=r["tier"],family=r["family"],want=when,prefix=prefix)
    if len(prefix)!=when or e.status is not Status.RUNNING:return dict(**r0,status="native-terminal")
    v=e.view;flat="".join(e.level.grid).encode();start=time.perf_counter();f=Footprint(v)
    truth=evaluate(flat,v,old,f,tmax);cases,stats,_=proposals.draw(v,old,maximum)
    records=[]
    for b,style in cases:
        result=evaluate(b,v,old,f,tmax)
        records.append(dict(flat=b.decode(),sha=digest(b),style=style,history=result,**fields(b,v)))
    actual=[list(e.level.start),when,"".join(map(str,prefix))];g0=fields(flat,v,e)
    return dict(**r0,status="measured",view=snapshot(v),previous=old,truth=truth,actual=actual,
         true_supported=actual in truth["matches"],fields=g0,worlds=records,
         shared=stats.tolist(),elapsed=time.perf_counter()-start,native=w9(v,old))

def summary(records):
    c=Counter();tiers={};timings=[]
    for d in records:
        c[d["status"]]+=1
        if d["status"]!="measured":continue
        s=Counter();tr=d["truth"];actual=d["actual"]
        s["true_generator"]+=actual[:2] in tr["pairs"];s["true_scan"]+=actual[:2] in tr["free"];s["true_w9"]+=d["true_supported"]
        s["true_active"]+=tr["state"]=="bounded";s["true_cap"]+=tr["censored"]
        row=Counter();timings.append(d["elapsed"])
        for z in d["worlds"]:
            h=z["history"];row["drawn"]+=1;row["generator"]+=bool(h["pairs"]);row["scan"]+=bool(h["free"]);row["policy"]+=bool(h["matches"])
            row["generator_tuples"]+=len(h["pairs"]);row["scan_tuples"]+=len(h["free"]);row["policy_tuples"]+=len(h["matches"])
            row["censored"]+=h["censored"];row["calls"]+=h["policy_steps"]
        for key in ("drawn","generator","scan","policy"):s[key+"_support"]+=bool(row[key])
        s["changed_support"]+=row["policy"]<row["generator"];s["policy_changes_given_scan"]+=row["policy"]<row["scan"]
        c.update(s);c.update(row);tiers.setdefault(d["tier"],Counter()).update(s)
    return dict(counts=c,tiers=tiers,elapsed_quantiles=np.quantile(timings,[0,.5,.9,1]).tolist())

def main(lane,n,maximum,tmax):
    records=[];folder=HERE/lane;folder.mkdir(exist_ok=True)
    for i,r in enumerate(rows_for(lane,n)):
        path=folder/(r["name"]+".json")
        if not path.exists():write(path,analyze(r,tmax,maximum,1+i%tmax))
        records.append(read(path))
        if len(records)%16==0:print(lane,len(records),summary(records)["counts"],flush=True)
    s=summary(records);write(HERE/(lane+"-summary.json"),dict(**s,hashes={p.name:sha(p) for p in sorted(folder.glob("*.json"))},
                           maximum=maximum,bound=tmax,records=len(records)))
    print(lane,s,flush=True)
if __name__=="__main__":main(sys.argv[1],*map(int,sys.argv[2:]))
