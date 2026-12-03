import json,sys,time
from collections import Counter
import numpy as np
from common import HERE,env,step,Status,w9,q9,MOVES,legal,snapshot,read,write,sha,digest
from history import Footprint,evaluate
from evidence import MODES,eligible,estimate,summary
from pilot import rows_for

def selected(row):
    e=env(row);pair=(None,None);acts=[];options=[]
    for _ in range(6):
        if e.status is not Status.RUNNING:break
        a=w9(e.view,pair);pair=step(e,a);acts.append(a)
        if e.status is Status.RUNNING and eligible(e.view,pair):options.append((acts.copy(),e.view,pair))
    if not options:return None
    wanted=1+int(digest(("history-training-step|"+row["geometry"]).encode())[:8],16)%6
    return min(options,key=lambda z:(abs(len(z[0])-wanted),len(z[0])))

def terminal(row,option):
    prefix,_,_=option;branches={}
    for first in legal(option[1]):
        e=env(row);pair=(None,None);actions=[];first_service=None;services=set()
        while e.status is Status.RUNNING:
            i=len(actions);a=prefix[i] if i<len(prefix) else first if i==len(prefix) else w9(e.view,pair)
            pair=step(e,a);actions.append(str(a));x,y=e.position;s=e.level.grid[y][x]
            if s in "FR":
                first_service=first_service or [e.steps,s];services.add(s)
        branches[str(first)]=dict(outcome=e.status.name,steps=e.steps,first=first_service,both=len(services)==2,
                                  end=[list(e.position),e.fuel,e.health],actions="".join(actions))
    return dict(branches=branches,grid=row["grid"],initial=[row["fuel"],row["health"]])

def main(lane,job):
    n={"fit":80,"cal":32}[lane];folder=HERE/(lane+"-"+job);folder.mkdir(exist_ok=True)
    files=[];c=Counter()
    for row in rows_for(lane,n):
        p=folder/(row["name"]+".json")
        if not p.exists():
            opt=selected(row);result=dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],status="skipped")
            if opt:
                prefix,v,old=opt;start=time.perf_counter();result.update(status="eligible",prefix=prefix,view=snapshot(v),previous=old,
                    native=w9(v,old),q=np.nan_to_num(q9(v,old),neginf=-1e6,posinf=1e6).tolist(),legal=legal(v))
                if job=="terminal":result.update(terminal(row,opt))
                else:
                    evidence=estimate(v,old);vals={m:summary(evidence,m) for m in MODES}
                    flat="".join(s.replace("A",".") for s in row["grid"]).encode();truth=evaluate(flat,v,old,Footprint(v))
                    result.update(evidence=evidence,summaries={m:[a.tolist(),n,k] for m,(a,n,k) in vals.items()},
                                  truth=truth,true_history=[list(env(row).level.start),len(prefix),"".join(map(str,prefix))])
                result["seconds"]=time.perf_counter()-start
            write(p,result)
        r=read(p);files.append([r["name"],r["geometry"],sha(p)]);c[r["status"]]+=1
        if r["status"]=="eligible":
            if job=="terminal":
                bs=r["branches"];base=bs[str(r["native"])]["outcome"]=="SUCCESS"
                c["directions"]+=len(bs);c["rescues"]+=sum(b["outcome"]=="SUCCESS" and not base for b in bs.values());c["losses"]+=sum(b["outcome"]!="SUCCESS" and base for b in bs.values())
            else:
                c["true_supported"]+=r["true_history"] in r["truth"]["matches"]
                for m,(_,number,_) in r["summaries"].items():c[m+"_worlds"]+=number;c[m+"_states"]+=number>0
        if len(files)%32==0:print(lane,job,len(files),c,flush=True)
    write(HERE/(lane+"-"+job+".json"),dict(files=files,counts=c))
if __name__=="__main__":main(*sys.argv[1:])
