from collections import Counter,defaultdict
import hashlib,sys
from common import HERE,rows,read,write,sha,restore,proposal,w9,eligible,Status,env,step
from branches import LIMIT,ARMS
from ledger import Ledger,fingerprint
def marks(ledger,word):
    """Recover exact service arrivals on the independent movement graph."""
    first={"F":None,"R":None};after=None;visits=[];p=ledger.source;f,h=ledger.start;last=None
    for t,a in enumerate(word,1):
        p=ledger.edges[p][int(a)];f-=1;h-=t%2==0;c=ledger.symbol[p]
        if c in "FR":
            if c=="F":f=100
            if c=="R":h=100
            if first[c] is None:first[c]=t
            if c=="R" and first["F"] is not None and after is None:after=t
            if last!=c:visits.append([t,c,f,h])
        last=c
    return first,after,visits
def verify_terminal(row,packet,ledger):
    for h,t in packet["trips"].items():
        assert hashlib.sha256(t["actions"].encode()).hexdigest()==h
        meta,_=ledger.replay(t["actions"]);assert (t["status"],t["steps"],t["end"])==(meta["outcome"],meta["steps"],meta["end"])
        assert (t["first"],t["repair_after_F"],t["visits"])==marks(ledger,t["actions"])
def option(i):
    records=Counter();deltas=[];public=defaultdict(list)
    for row in rows(i):
        assert row["geometry"]==fingerprint(row["grid"])
        z=read(HERE/f"options-{i}"/(row["name"]+".json"));event=z["event"];records["all_maps"]+=1
        if event is None:continue
        ledger=Ledger(row);verify_terminal(row,z,ledger);records["branches"]+=1
        trips={m:z["trips"][k] for m,k in z["chosen"].items()};t0=event["step"]
        records["distinct_trips"]+=len(z["trips"]);records["steps"]+=sum(t["steps"] for t in z["trips"].values())
        for m in ARMS:
            t=trips[m];assert t["actions"][:t0]==event["prefix"]
            for j in t["overrides"]:
                assert j>=t0 and j<t0+LIMIT[m]
                if m!="w9":
                    cf=next((k for k,val,_,_ in t["visits"] if val=="F" and k>t0),None)
                    if cf is not None:assert j<cf
                    if m=="to_service":
                        cs=next((k for k,_,_,_ in t["visits"] if k>t0),None)
                        if cs is not None:assert j<cs
        lookup={0:"w9",1:"one",2:"two",4:"four",8:"eight"};full=trips["to_f"]["actions"]
        for cut,view,old,own in z["states"]:
            k=t0+cut;other=trips[lookup[cut]]["actions"];assert other[:k]==full[:k]
            _,d=ledger.replay(full[:k+1],at=[k],terminal=False);v=restore(view);state=d[k]
            assert [list(v.position),[v.fuel,v.health],[v.fuel_distance,v.repair_distance],old]==[state["position"],state["stock"],state["gauge"],state["previous"]]
            assert w9(v,tuple(old))==own and int(other[k])==own
            records["training_cuts_verified"]+=1
            snippet=hashlib.sha256(__import__("json").dumps([view,old],separators=(",",":")).encode()).hexdigest()
            public[snippet].append((row["name"],cut))
        for m,b in (("one","w9"),("two","one"),("four","two"),("eight","four"),("to_f","eight"),("to_service","to_f")):
            x,y=trips[m],trips[b];sx=x["status"]=="SUCCESS";sy=y["status"]=="SUCCESS"
            if sx==sy:continue
            at=next(j for j,(a,z) in enumerate(zip(x["actions"],y["actions"])) if a!=z)
            info=[]
            for tr in (x,y):
                _,s=ledger.replay(tr["actions"][:at+1],at=[at],terminal=False);info.append(s[at])
            assert info[0]["gauge"]==info[1]["gauge"] and info[0]["stock"]==info[1]["stock"]
            deltas.append(dict(name=row["name"],pair=[m,b],direction_step=at+1,ordinal=at-t0+1,status=[x["status"],y["status"]],
                    original_stock=info[0]["stock"],prior=info[0]["previous"],gauge=info[0]["gauge"],next=[info[0]["next"],info[1]["next"]],
                    chosen=[info[0]["chosen"],info[1]["chosen"]],first=[x["first"],y["first"]],R_after_F=[x["repair_after_F"],y["repair_after_F"]]))
    return dict(stats=records,deltas=deltas,public=public)
def main(name,stages):
    total=Counter();events=[];seen=defaultdict(list);by={}
    for i in stages:
        z=option(i);total.update(z["stats"]);events+=z["deltas"];by[str(i)]=z["stats"]
        for k,val in z["public"].items():seen[k]+=val
    repeat={k:v for k,v in seen.items() if len(v)>1}
    write(HERE/(name+"-physics.json"),dict(stages=by,counts=total,changes=events,unique_cut_inputs=len(seen),repeated_inputs=repeat))
    print("independent physics",name,total,len(events),flush=True)
if __name__=="__main__":
    istrain=sys.argv[1]=="train";main("train" if istrain else "internal",range(104,114) if istrain else range(114,118))
