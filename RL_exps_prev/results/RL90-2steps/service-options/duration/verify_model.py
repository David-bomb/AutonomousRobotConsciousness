from collections import Counter
import hashlib,sys
import numpy as np
from common import HERE,env,rows,Status,step,w9,read,write,sha,restore,proposal
from ledger import Ledger
from check_routes import verify_terminal
from model import Controller,features,FEATURES
from autonomous import configured
def check_fit():
    z=read(HERE/"training-rows.json");heads=read(HERE/"heads.json")["heads"];report={}
    for key,h in heads.items():
        rs=z["one" if key=="one" else "full"];xx=np.array([r["x"] for r in rs])[:,h["ix"]];y=np.array([r["y"] for r in rs]);w=np.array([r["weight"] for r in rs])
        by={g:0. for g in {r["geometry"] for r in rs}}
        for r in rs:
            by[r["geometry"]]+=r["weight"];assert abs(r["y"]-(sum(r["continuations"])/len(r["continuations"])-r["base"]))<1e-14
        assert all(abs(p-1)<1e-12 for p in by.values())
        x=np.column_stack((np.ones(len(y)),np.clip((xx-h["mean"])/h["sd"],-6,6)));d=len(h["ix"])
        a=np.vstack((x*np.sqrt(w)[:,None],np.column_stack((np.zeros(d),2*np.eye(d)))))
        b=np.r_[y*np.sqrt(w),np.zeros(d)];coef=np.linalg.lstsq(a,b,rcond=None)[0];diff=float(np.max(np.abs(coef-h["coef"])));assert diff<1e-10
        report[key]=dict(obs=len(rs),geometries=len(by),positive=int((y>0).sum()),negative=int((y<0).sum()),zero=int((y==0).sum()),fit_max_abs_error=diff)
    return report
def check_public(stage):
    conf=configured(stage);tot=Counter();records=[]
    for row in rows(stage):
        root=HERE/f"api-{stage}"/(row["name"]+".json")
        saved=HERE/f"autonomous-{stage}"/(row["name"]+".json");stamp=sha(saved)
        if root.exists():
            data=read(root);assert data["source"]==stamp;tot.update(data["counts"]);records.append([row["name"],sha(root)]);continue
        z=read(saved);ledger=Ledger(row);verify_terminal(row,z,ledger);c=Counter()
        for h,trip in z["trips"].items():
            modes=[m for m,n in z["chosen"].items() if n==h];models={m:Controller(*conf[m]) for m in modes if conf[m]};explicit={m:Controller(*conf[m]) for m in modes if conf[m]}
            e=env(row);old=(None,None);over={j[0] for j in trip["overrides"]}
            for t,ch in enumerate(trip["actions"]):
                v=e.view
                for m in modes:
                    if m=="w9":a=w9(v,old)
                    else:
                        q=models[m].scores(v);a=int(q.argmax());assert len(q)==8 and not np.isnan(q).any()
                        if t<2 or t in over:assert np.array_equal(q,explicit[m].scores(v,old));c["explicit"]+=1
                        assert set(models[m].__dict__)=={"head","threshold","previous"} and models[m].previous==(v.fuel_distance,v.repair_distance)
                    assert a==int(ch);c["public_policy_steps"]+=1
                old=step(e,int(ch))
            assert e.status.name==trip["status"];c["physical_routes"]+=1;c["policy_episodes"]+=len(modes)
        write(root,dict(source=stamp,counts=c));records.append([row["name"],sha(root)]);tot.update(c)
    write(HERE/f"api-{stage}.json",dict(counts=tot,files=records));print("public API",stage,tot,flush=True)
def alias():
    z=read(HERE/"choice.json");head=z["heads"]["all"];records=[]
    for i in range(104,114):
        if len(records)>=8:break
        for row in rows(i):
            item=read(HERE/f"options-{i}"/(row["name"]+".json"));event=item["event"]
            if event is None:continue
            v=restore(event["view"]);pair=tuple(event["previous"]);expected=Controller(head,z["threshold"]).scores(v,pair)
            grid=row["grid"];found=False
            for y,l in enumerate(v.memory):
                if found:break
                for x,c in enumerate(l):
                    if c!="?" or grid[y][x] not in ".#" or not(0<x<len(l)-1 and 0<y<len(grid)-1):continue
                    g=grid.copy();s=list(g[y]);s[x]="#" if s[x]=="." else ".";g[y]="".join(s)
                    try:
                        e=env(dict(row,grid=g));old=(None,None);alt=Controller(head,z["threshold"])
                        for ch in event["prefix"]:alt.scores(e.view);old=step(e,int(ch))
                        if e.status is not Status.RUNNING or e.view!=v or old!=pair:continue
                    except (AssertionError,ValueError,KeyError):continue
                    assert np.array_equal(alt.scores(e.view),expected)
                    records.append(dict(row=row["name"],modified=[x,y],original=grid[y][x],replacement=g[y][x],prefix_length=event["step"],same_scores=True))
                    found=True;break
            if len(records)>=8:break
    assert len(records)==8;return records
if __name__=="__main__":
    if sys.argv[1]=="model":
        write(HERE/"model-audit.json",dict(fit=check_fit(),hidden_aliases=alias()))
    else:
        for x in sys.argv[1:]:check_public(int(x))
