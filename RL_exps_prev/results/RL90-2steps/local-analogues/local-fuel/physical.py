"""One changed choice or a complete public controller, through the ordinary simulator."""
from collections import Counter
import sys
from common import HERE,rows,env,step,q9,Status,read,write,sha,snapshot,restore
from controller import Controller
from ledger import Ledger
def ride(row,forced=None,model=None):
    e=env(row);old=(None,None);word=[];inter=[];first=None;served=set();at=None
    while e.status is Status.RUNNING:
        v=e.view;own=int(q9(v,old).argmax());a=own
        if model is not None:
            q=model.scores(v);a=int(q.argmax())
            if a!=own:inter.append(e.steps)
        if forced:
            t=forced["step"]
            if e.steps<t:assert own==int(forced["prefix"][e.steps])
            if e.steps==t:
                assert own==forced["own"] and list(old)==forced["old"];a=forced["alternative"];inter.append(t)
                at=dict(view=snapshot(v),previous=old,own=own,action=a)
        old=step(e,a);word.append(str(a));x,y=e.position;symbol=e.level.grid[y][x]
        if symbol in "FR":first=first or [e.steps,symbol];served.add(symbol)
    return dict(actions="".join(word),steps=e.steps,outcome=e.status.name,end=[list(e.position),e.fuel,e.health],
        first=first,both=len(served)==2,interventions=inter,snapshot=at)
def check(ledger,trip):
    answer,_=ledger.replay(trip["actions"]);assert all(trip[k]==v for k,v in answer.items())
def summarize(records):
    c=Counter();changed=[]
    for rec in records:
        a,b=rec["baseline"],rec["treatment"];sa=a["outcome"]=="SUCCESS";sb=b["outcome"]=="SUCCESS"
        c["maps"]+=1;c["w9_success"]+=sa;c["candidate_success"]+=sb;c["rescues"]+=sb and not sa;c["losses"]+=sa and not sb
        c["first_delta"]+=int(bool(b["first"]))-int(bool(a["first"]));c["both_delta"]+=int(b["both"])-int(a["both"])
        c["physical_actions"]+=len(a["actions"])+len(b["actions"])
        if a["actions"]!=b["actions"]:
            c["changed"]+=1;changed.append(dict(name=rec["name"],geometry=rec["geometry"],W9=a["outcome"],candidate=b["outcome"],
                steps=[a["steps"],b["steps"]],first=[a["first"],b["first"]],overrides=b["interventions"],direction=rec.get("event")))
    c["net"]=c["rescues"]-c["losses"];return dict(counts=c,cases=changed)
def single():
    v=read(HERE/"validation.json");events=sorted(v["methods"]["full"]["changed"],key=lambda x:x["geo"])[:24]
    allrows={r["geometry"]:r for i in range(106,110) for r in rows("bank-"+str(i))};records=[]
    for e in events:
        row=allrows[e["geo"]];p=HERE/"paired-trips"/(row["name"]+".json")
        if not p.exists():
            a=ride(row);b=ride(row,e);assert b["interventions"]==[e["step"]] and a["actions"][:e["step"]]==b["actions"][:e["step"]]
            write(p,dict(name=row["name"],geometry=row["geometry"],event=e,baseline=a,treatment=b))
        r=read(p);ledger=Ledger(row)
        for tr in (r["baseline"],r["treatment"]):check(ledger,tr)
        records.append(r)
    result=summarize(records);result["validation_sha"]=sha(HERE/"validation.json");write(HERE/"paired-finishes.json",result)
    print("physical single intervention",result["counts"],flush=True)
def autonomous(stage):
    assert read(HERE/"validation.json")["qualified"] and stage in ("bank-101","bank-102","bank-103")
    threshold=read(HERE/"choice.json")["threshold"];records=[]
    for row in rows(stage):
        p=HERE/("trips-"+stage)/(row["name"]+".json")
        if not p.exists():
            a=ride(row);b=ride(row,model=Controller(threshold));write(p,dict(name=row["name"],geometry=row["geometry"],baseline=a,treatment=b))
        r=read(p);led=Ledger(row)
        for tr in (r["baseline"],r["treatment"]):check(led,tr)
        records.append(r)
    z=summarize(records);write(HERE/(stage+"-finishes.json"),z);print(stage,z["counts"],flush=True)
if __name__=="__main__":
    if sys.argv[1]=="single":single()
    else:autonomous(sys.argv[1])
