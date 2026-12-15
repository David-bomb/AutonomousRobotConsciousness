from collections import Counter
import sys
from common import HERE,rows,env,step,w9,proposal,eligible,Status,snapshot,read,write,sha,reset_cache
ARMS=("w9","one","two","four","eight","to_f","to_service")
LIMIT={"w9":0,"one":1,"two":2,"four":4,"eight":8,"to_f":1000000,"to_service":1000000}
def find_branch(row):
    e=env(row);old=(None,None);word=[]
    while e.status is Status.RUNNING and e.steps<64:
        v=e.view
        if eligible(v,old,3):
            own=w9(v,old);a,gap,supported=proposal(v,old)
            if supported and a!=own:return dict(step=e.steps,prefix="".join(word),view=snapshot(v),previous=old,own=own,alternative=a,margin=gap)
        own=w9(v,old);old=step(e,own);word.append(str(own));x,y=e.position
        if e.level.grid[y][x]=="F":break
    return None
def pathways(row,event):
    start=event["step"];remain=list(ARMS);chosen={};trips={};training=[]
    while remain:
        e=env(row);old=(None,None);leader=remain[0];same=set(remain);word=[];first={"F":None,"R":None};after=None;lastmark=None;visits=[];anchors=[];overrides=[]
        ended=False;repaired=False
        while e.status is Status.RUNNING:
            v=e.view;t=e.steps;own=w9(v,old);dt=t-start;a=own
            if t<start:
                assert own==int(event["prefix"][t])
            elif not ended and any(dt<LIMIT[m] and not(m=="to_service" and repaired) for m in same):
                a,margin,support=proposal(v,old)
            picks={m:(a if dt>=0 and not ended and dt<LIMIT[m] and not(m=="to_service" and repaired) else own) for m in same}
            chosen_action=picks[leader];same={m for m in same if picks[m]==chosen_action}
            if chosen_action!=own:overrides.append(t)
            if dt in (0,1,2,4,8) and not ended:
                anchors.append((dt,snapshot(v),old,own))
            old=step(e,chosen_action);word.append(str(chosen_action));x,y=e.position;mark=e.level.grid[y][x]
            if mark in "FR":
                if mark!=lastmark:visits.append([e.steps,mark,e.fuel,e.health])
                if first[mark] is None:first[mark]=e.steps
                if mark=="R" and first["F"] is not None and after is None:after=e.steps
                if t>=start:
                    if mark=="F":ended=True
                    if mark=="R":repaired=True
            lastmark=mark
        path="".join(word);import hashlib
        key=hashlib.sha256(path.encode()).hexdigest();assert key not in trips and leader in same
        trips[key]=dict(actions=path,status=e.status.name,steps=e.steps,first=first,repair_after_F=after,visits=visits,
                        end=[list(e.position),e.fuel,e.health],overrides=overrides)
        if "to_f" in same:training=anchors
        for m in same:chosen[m]=key
        remain=[m for m in remain if m not in same]
    return dict(chosen=chosen,trips=trips,states=training)
def main(i):
    assert 104<=i<=117
    if i>=114:assert (HERE/"diagnostic-lock.json").exists()
    manifest={};c=Counter()
    for row in rows(i):
        p=HERE/f"options-{i}"/(row["name"]+".json")
        if not p.is_file():
            reset_cache();event=find_branch(row)
            z=dict(name=row["name"],geometry=row["geometry"],event=event)
            if event:z.update(pathways(row,event))
            write(p,z)
        z=read(p);assert z["geometry"]==row["geometry"];manifest[row["geometry"]]=sha(p)
        if z["event"]:
            c["branches"]+=1;c["distinct_trips"]+=len(z["trips"]);s={}
            for m,k in z["chosen"].items():
                s[m]=z["trips"][k]["status"]=="SUCCESS";c[m]+=s[m]
            c["changes_after_one"]+=any(s[m]!=s["one"] for m in ("two","four","eight","to_f"))
    write(HERE/f"options-{i}.json",dict(counts=c,files=manifest));print("bank",i,c,flush=True)
if __name__=="__main__":
    for i in map(int,sys.argv[1:]):main(i)
