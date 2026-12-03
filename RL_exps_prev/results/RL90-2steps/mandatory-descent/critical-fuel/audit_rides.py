from collections import Counter
import hashlib,sys
import numpy as np
from common import HERE,rows,read,write,restore,env,step,Status,sha,MOVES
from control import Public
from domain import allowed_state
from autonomous import configurations
from ledger import Ledger,fingerprint
def replay(l,tr,at=()):
    meta,states=l.replay(tr["actions"],at)
    assert (meta["outcome"],meta["steps"],meta["end"])==(tr["status"],tr["steps"],tr["end"])
    p=l.source;first={"F":None,"R":None};after=None
    for i,ch in enumerate(tr["actions"],1):
        p=l.edges[p][int(ch)];s=l.symbol[p]
        if s in "FR" and first[s] is None:first[s]=i
        if s=="R" and first["F"] is not None and after is None:after=i
    assert (first,after)==(tr["first"],tr["after"]);return states
def terminal(i):
    c=Counter();decisive=[]
    for row in rows(i):
        z=read(HERE/f"returns-{i}"/(row["name"]+".json"));l=Ledger(row)
        for event,pair in zip(z["events"],z["routes"]):
            t=event["step"];c["pairs"]+=1;states=[]
            for tr,act in zip(pair,(event["own"],event["alt"])):
                assert tr["actions"][:t+1]==event["prefix"]+str(act);states.append(replay(l,tr,[t])[t]);c["physical_steps"]+=tr["steps"]
            c["after_previous_intervention"]+=event["after_first"]
            assert states[0]["gauge"]==states[1]["gauge"]==event["obs"][5:7] and states[0]["stock"]==event["obs"][7:9]
            assert states[0]["previous"]==event["old"] and [a for a,x in enumerate(states[0]["labels"][0]) if x==1]==event["truth"]
            f=states[0]["gauge"][0];b,a=[s["next"][0]==f-1 for s in states]
            direction="corrected" if a and not b else "spoiled" if b and not a else "both_shorter" if a else "neither_shorter"
            w,u=[tr["status"]=="SUCCESS" for tr in pair]
            segment="after" if event["after_first"] else "first"
            result="rescue" if u and not w else "loss" if w and not u else "both_finished" if u else "both_failed"
            c["direction/"+segment+"/"+direction+"/"+result]+=1
            c["first_F_changed"]+=pair[0]["first"]["F"]!=pair[1]["first"]["F"]
            c["later_R_changed"]+=pair[0]["after"]!=pair[1]["after"]
            if (pair[0]["status"]=="SUCCESS")!=(pair[1]["status"]=="SUCCESS"):
                decisive.append(dict(name=row["name"],step=t+1,after=event["after_first"],gauge=states[0]["gauge"],
                  next=[s["next"] for s in states],actions=[event["own"],event["alt"]],stock=states[0]["stock"],
                  first=[x["first"] for x in pair],next_repair=[x["after"] for x in pair],statuses=[x["status"] for x in pair],steps=[x["steps"] for x in pair]))
    write(HERE/f"terminal-audit-{i}.json",dict(counts=c,changes=decisive));print("physical pairs",i,c,flush=True)
def natural(i):
    params,configs=configurations(i);params={"threshold":0.0,**params};tot=Counter();examples=[];manifest=[]
    for row in rows(i):
        src=HERE/f"trips-{i}"/(row["name"]+".json");z=read(src);l=Ledger(row);dst=HERE/f"api-{i}"/(row["name"]+".json")
        if not dst.exists():
            c=Counter();cases=[]
            for h,tr in z["routes"].items():
                assert h==hashlib.sha256(tr["actions"].encode()).hexdigest()
                ids=[m for m,hh in z["chosen"].items() if hh==h];tt={ev["step"] for ev in tr["overrides"]};states=replay(l,tr,tt);e=env(row);old=(None,None)
                models={m:Public(params,*configs[m]) for m in ids};explicit={m:Public(params,*configs[m]) for m in ids};c["physical_routes"]+=1;c["policy_episodes"]+=len(ids)
                for t,ch in enumerate(tr["actions"]):
                    for m in ids:
                        p=models[m].scores(e.view);assert len(p)==8 and int(p.argmax())==int(ch),(i,row["name"],m,t,ch)
                        c["public_actions"]+=1
                        if t<2 or t in tt:
                            assert np.array_equal(p,explicit[m].scores(e.view,old));c["explicit_calls"]+=1
                    old=step(e,int(ch))
                assert e.status.name==tr["status"]
                for ev in tr["overrides"]:
                    s=states[ev["step"]];v=restore(ev["obs"]);assert allowed_state(v,tuple(ev["old"])) and s["gauge"]==ev["obs"][5:7] and s["previous"]==ev["old"]
                    assert ev["chosen"]==s["chosen"]
                    for m in ids:
                        c[m+"/changed_actions"]+=1;c[m+"/corrected"]+=s["labels"][0][ev["own"]]!=1 and s["labels"][0][ev["chosen"]]==1
                        c[m+"/spoiled"]+=s["labels"][0][ev["own"]]==1 and s["labels"][0][ev["chosen"]]!=1
            base=z["routes"][z["chosen"]["w9"]]
            for m,h in z["chosen"].items():
                tr=z["routes"][h]
                if not tr["overrides"]:continue
                ev=tr["overrides"][0];t=ev["step"];s=replay(l,tr,[t])[t];bs=replay(l,base,[t])[t]
                assert tr["actions"][:t]==base["actions"][:t]
                cases.append(dict(method=m,name=row["name"],geometry=row["geometry"],step=t+1,stock=s["stock"],gauge=s["gauge"],next=[bs["next"],s["next"]],
                    actions=[ev["own"],ev["chosen"]],truth=[a for a,d in enumerate(s["labels"][0]) if d==1],
                    statuses=[base["status"],tr["status"]],steps=[base["steps"],tr["steps"]],first=[base["first"],tr["first"]],after=[base["after"],tr["after"]]))
            write(dst,dict(source=sha(src),counts=c,cases=cases))
        r=read(dst);assert r["source"]==sha(src);tot.update(r["counts"]);examples+=r["cases"];manifest.append([row["geometry"],sha(dst)])
    write(HERE/f"api-{i}.json",dict(counts=tot,cases=examples,files=manifest));print("API",i,tot,flush=True)
if __name__=="__main__":
    for a in sys.argv[2:]:
        (terminal if sys.argv[1]=="terminal" else natural)(int(a))
