from collections import Counter,defaultdict
import time
from common import HERE,env,step,Status,w9,legal,MOVES,read,write,sha,snapshot
from collect import terminal
from pilot import rows_for
from evidence import eligible,estimate,summary,MODES

def screen(row):
    e=env(row);pair=(None,None);prefix=[];chosen=None;reached=False
    while e.status is Status.RUNNING:
        v=e.view;a=w9(v,pair);t=len(prefix)
        if 1<=t<=6 and chosen is None and eligible(v,pair):
            service="F" if v.fuel-v.fuel_distance<=2*v.health-v.repair_distance else "R";d=e._lengths[service];p=v.position
            def advance(act):
                dx,dy=MOVES[act].value;return d[p]-d[p[0]+dx,p[1]+dy]
            alternatives=[b for b in legal(v) if advance(b)==1]
            if advance(a)<1 and alternatives:chosen=(prefix.copy(),v,pair,service,alternatives)
        pair=step(e,a);prefix.append(a);x,y=e.position
        if e.level.grid[y][x] in "FR":reached=True;break
    return chosen,("service" if reached else "failure")

def main():
    files=[];screened=Counter();quota=Counter();outcomes=Counter()
    candidates=rows_for("boundary",1200)
    for tier in ("H3","H4"):
        for r in [z for z in candidates if z["tier"]==tier][32:]:
            if min(quota[tier+"/"+s] for s in ("service","failure"))>=16:break
            chosen,s=screen(r);screened[tier]+=1;key=tier+"/"+s
            if chosen is None or quota[key]>=16:continue
            p=HERE/"service-panel"/(r["name"]+".json")
            if not p.exists():
                prefix,v,pair,kind,downs=chosen;start=time.perf_counter();out=terminal(r,(prefix,v,pair));e=estimate(v,pair)
                vals={m:summary(e,m) for m in MODES}
                write(p,dict(name=r["name"],geometry=r["geometry"],tier=tier,group=s,prefix=prefix,view=snapshot(v),
                    previous=pair,native=w9(v,pair),target_sensor=kind,true_decreasing=downs,evidence=e,
                    summaries={m:[a.tolist(),n,ph] for m,(a,n,ph) in vals.items()},seconds=time.perf_counter()-start,**out))
            z=read(p);base=z["branches"][str(z["native"])]["outcome"]=="SUCCESS"
            for b in z["branches"].values():
                outcomes["branches"]+=1;outcomes["rescues"]+=b["outcome"]=="SUCCESS" and not base;outcomes["losses"]+=b["outcome"]!="SUCCESS" and base
            files.append([r["name"],r["geometry"],sha(p)]);quota[key]+=1
            if len(files)%8==0:print("service panel",len(files),quota,outcomes,flush=True)
    write(HERE/"service-panel.json",dict(records=files,screened=screened,quota=quota,outcomes=outcomes,plan=sha(HERE/"service-panel.md")))
if __name__=="__main__":main()
