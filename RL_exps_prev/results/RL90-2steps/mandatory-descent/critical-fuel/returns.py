from collections import Counter
import sys
import numpy as np
from common import HERE,env,rows,w9,step,Status,snapshot,restore,read,write,sha
from domain import allowed_state,core
from learner import prediction
from control import action,terminal_x,ridge
from samples import true_set
def discover(row,head,first=None):
    e=env(row);old=(None,None);prefix="";after=False
    while e.status is Status.RUNNING and e.steps<100:
        v=e.view;own=w9(v,old);a=own
        if first is not None and e.steps==first["step"]:a=first["alt"];after=True
        elif (first is None or after) and allowed_state(v,old):
            p=prediction(v,old,head);alt=action(v,old,p,.10)
            if alt!=own:
                return dict(step=e.steps,prefix=prefix,obs=snapshot(v),old=old,own=own,alt=alt,
                    truth=true_set(e),p=p.tolist(),x=terminal_x(v,old,p,alt,own).tolist(),after_first=after)
        old=step(e,a);prefix+=str(a);x,y=e.position
        if e.level.grid[y][x]=="F":break
    return None
def finish(row,event,choice):
    e=env(row);old=(None,None);word=[];first={"F":None,"R":None};after=None
    while e.status is Status.RUNNING:
        t=e.steps;v=e.view;a=int(event["prefix"][t]) if t<event["step"] else choice if t==event["step"] else w9(v,old)
        if t==event["step"]:
            assert v==restore(event["obs"]) and old==tuple(event["old"]) and w9(v,old)==event["own"]
        old=step(e,a);word.append(str(a));x,y=e.position;s=e.level.grid[y][x]
        if s in "FR":
            if first[s] is None:first[s]=e.steps
            if s=="R" and first["F"] is not None and after is None:after=e.steps
    return dict(actions="".join(word),steps=e.steps,status=e.status.name,first=first,after=after,end=[list(e.position),e.fuel,e.health])
def collect(i):
    head=read(HERE/"heads.json")["heads"]["full"];c=Counter();files=[]
    for row in rows(i):
        p=HERE/f"returns-{i}"/(row["name"]+".json")
        if not p.exists():
            first=discover(row,head);events=[];routes=[]
            for ev in ([first] if first else []):
                pair=[finish(row,ev,a) for a in (ev["own"],ev["alt"])];events.append(ev);routes.append(pair)
                nxt=discover(row,head,first)
                if nxt is not None:
                    assert pair[1]["actions"][:nxt["step"]]==nxt["prefix"] and int(pair[1]["actions"][nxt["step"]])==nxt["own"]
                    events.append(nxt);routes.append([pair[1],finish(row,nxt,nxt["alt"])])
            write(p,dict(geometry=row["geometry"],name=row["name"],events=events,routes=routes))
        z=read(p);assert z["geometry"]==row["geometry"];c["geometries"]+=bool(z["events"]);c["pairs"]+=len(z["events"]);c["maps"]+=1
        for pair in z["routes"]:
            d=int(pair[1]["status"]=="SUCCESS")-int(pair[0]["status"]=="SUCCESS");c["rescues"]+=d>0;c["losses"]+=d<0
        files.append([row["geometry"],sha(p)])
    write(HERE/f"returns-{i}.json",dict(counts=c,files=files));print("terminal",i,c,flush=True)
def fit():
    xs=[];ys=[];ws=[];gs=set();split=Counter()
    for i in range(233,241):
        for r in rows(i):
            z=read(HERE/f"returns-{i}"/(r["name"]+".json"))
            for e,p in zip(z["events"],z["routes"]):
                gs.add(r["geometry"]);xs.append(e["x"]);y=int(p[1]["status"]=="SUCCESS")-int(p[0]["status"]=="SUCCESS");ys.append(y);ws.append(1/len(z["events"]))
                nm="after" if e["after_first"] else "first";split[nm+"/events"]+=1;split[nm+"/rescue"]+=y>0;split[nm+"/loss"]+=y<0
    gate=len(gs)>=40 and ys.count(1)>=5 and ys.count(-1)>=3;h=ridge(xs,ys,ws) if gate else None
    obj=dict(terminal_head=h,eligible=gate,geometries=len(gs),pairs=len(ys),rescue=ys.count(1),loss=ys.count(-1),cohorts=split,heads=sha(HERE/"heads.json"))
    write(HERE/"terminal-fit.json",obj);print("return head",len(gs),len(ys),ys.count(1),ys.count(-1),gate,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="fit":fit()
    else:
        for s in sys.argv[1:]:collect(int(s))
