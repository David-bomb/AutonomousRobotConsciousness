from collections import Counter
from functools import lru_cache
import hashlib,json,sys
from pair_common import HERE,env,step,Status,q9,snapshot,query_key,read,write,sha
from paired import MODES,applicable,assess

def store_query(stage,v,old,result):
    key=query_key(v,old);p=HERE/("observations-"+stage)/(key+".json")
    if not p.exists():write(p,dict(view=snapshot(v),previous=old,**result))
    return key

def rollout(row,stage):
    e=env(row);routes={};chosen={};remaining=list(MODES)
    @lru_cache(12000)
    def decide(v,old):
        own=int(q9(v,old).argmax())
        if not applicable(v,old):return own,False,None,None
        result=assess(v,old,own)
        if result is None:return own,True,None,None
        key=store_query(stage,v,old,result)
        return own,True,key,{m:z["selected"] for m,z in result["fields"].items()}
    while remaining:
        e.reset();leader=remaining[0];same=set(remaining);actions=[];offers=[];interventions=[];first=None;types=set();old=(None,None);scope=0
        while e.status is Status.RUNNING:
            v=e.view;own,inside,key,choices=decide(v,old);scope+=inside
            ds=dict.fromkeys(MODES,own)
            if choices:ds.update(choices)
            a=ds[leader];same={m for m in same if ds[m]==a};previous=old;old=step(e,a);actions.append(str(a))
            if choices:
                ev=dict(step=e.steps,key=key,position=v.position,stock=[v.fuel,v.health],readings=old,previous=previous,
                        own=own,chosen=a,next=[e.view.fuel_distance,e.view.repair_distance],prior_intervention=bool(interventions))
                offers.append(ev)
                if a!=own:interventions.append(e.steps)
            x,y=e.position;s=e.level.grid[y][x]
            if s in "FR":first=first or [e.steps,s];types.add(s)
        path="".join(actions);h=hashlib.sha256(path.encode()).hexdigest();assert leader in same and h not in routes
        routes[h]=dict(actions=path,steps=e.steps,outcome=e.status.name,end=[list(e.position),e.fuel,e.health],
                       first=first,both=len(types)==2,applicable=scope,offers=offers,interventions=interventions)
        for m in same:chosen[m]=h
        remaining=[m for m in remaining if m not in same]
    return dict(name=row["name"],geometry=row["geometry"],initial=[row["fuel"],row["health"]],routes=routes,chosen=chosen)

def summarize(records):
    methods={};pairs={}
    for m in MODES:
        c=Counter()
        for r in records:
            t=r["routes"][r["chosen"][m]];c[t["outcome"]]+=1;c["steps"]+=t["steps"];c["first"]+=t["first"] is not None;c["both"]+=t["both"]
            c["applicable_steps"]+=t["applicable"];c["offers"]+=len(t["offers"]);c["interventions"]+=len(t["interventions"]);c["changed"]+=r["chosen"][m]!=r["chosen"]["wave9"]
            c["post_intervention_offers"]+=sum(e["prior_intervention"] for e in t["offers"])
        methods[m]=dict(c)
    for left in MODES:
        for right in MODES:
            if left==right:continue
            gains=[];losses=[];changed=[]
            for r in records:
                a,b=[r["routes"][r["chosen"][m]] for m in (left,right)]
                if a["actions"]!=b["actions"]:changed.append(r["name"])
                if (a["outcome"]=="SUCCESS")!=(b["outcome"]=="SUCCESS"):(gains if a["outcome"]=="SUCCESS" else losses).append(r["name"])
            pairs[left+"|"+right]=dict(gains=gains,losses=losses,changed=changed)
    return dict(methods=methods,pairs=pairs,distinct_routes=sum(len(r["routes"]) for r in records),episodes=len(records)*len(MODES))

def main(stage):
    from seal import verify
    verify();assert stage in ("hold-1","hold-2")
    p=HERE/(stage+".jsonl");assert sha(p)==read(HERE/"banks.json")["banks"][stage]["sha"];rows=list(map(json.loads,p.read_bytes().splitlines()));records=[]
    for row in rows:
        dst=HERE/("trips-"+stage)/(row["name"]+".json")
        if not dst.exists():write(dst,rollout(row,stage))
        r=read(dst);assert r["geometry"]==row["geometry"] and set(r["chosen"])==set(MODES);records.append(r)
        if len(records)%10==0:print(stage,len(records),flush=True)
    result=summarize(records);write(HERE/(stage+"-result.json"),result)
    print(stage,{m:c.get("SUCCESS",0) for m,c in result["methods"].items()},flush=True)
if __name__=="__main__":main(sys.argv[1])
