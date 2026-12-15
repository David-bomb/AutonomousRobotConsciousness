"""Re-derive all terminal outcomes, next readings and departure evidence from grid and action strings."""
from collections import Counter,defaultdict
from pathlib import Path
import json,hashlib
from common import HERE,FRESH,env,Status,step,restore,q9,w9,snapshot,read,write,sha
from history import Footprint,evaluate
from ledger import Ledger,fingerprint

def main():
    counts=Counter();groups={};seen=set();prior=set((HERE/"excluded.txt").read_text().splitlines());training=set()
    fr=read(HERE/"freeze.json");chosen=fr["primary"]
    for lane in ("fit","cal","service-panel"):
        files=read(HERE/(lane+"-terminal.json"))["files"] if lane!="service-panel" else read(HERE/"service-panel.json")["records"]
        folder=HERE/(lane+"-terminal" if lane!="service-panel" else lane)
        for name,geom,h in files:
            p=folder/(name+".json");assert sha(p)==h and geom not in training;training.add(geom)
            r=read(p)
            if r.get("status")=="skipped":continue
            led=Ledger(dict(grid=r["grid"],fuel=r["initial"][0],health=r["initial"][1]))
            assert fingerprint(r["grid"])==geom;prefix="".join(map(str,r["prefix"]));t=len(prefix);base=r["native"]
            for key,b in r["branches"].items():
                assert b["actions"].startswith(prefix+key)
                meta,states=led.replay(b["actions"],[t]);assert all(b[k]==val for k,val in meta.items())
                state=states[t];assert state["gauge"]==r["view"][5:7] and state["previous"]==r["previous"] and state["stock"]==r["view"][7:9]
                counts[lane+"_branches"]+=1;counts[lane+"_actions"]+=b["steps"]
                counts[lane+"_success"]+=b["outcome"]=="SUCCESS"
    extra=read(HERE/"external-summary.json")
    for name,h in extra["files"]:assert sha(HERE/"external"/(name+".json"))==h
    effects={};post={};tiers={}
    for stage in ("pick","hold-1","hold-2"):
        p=HERE/(stage+".jsonl");assert sha(p)==read(HERE/"banks.json")["banks"][stage]["sha"]
        rows=list(map(json.loads,p.read_bytes().splitlines()));fresh={r["geometry"] for r in rows}
        assert len(fresh)==100 and fresh.isdisjoint(prior|seen|training);seen|=fresh
        c=Counter();effects[stage]=[];changes=Counter();tier=defaultdict(Counter)
        for row in rows:
            led=Ledger(row);r=read(HERE/("trips-"+stage)/(row["name"]+".json"))
            assert row["geometry"]==r["geometry"]==fingerprint(row["grid"])
            for key,b in r["routes"].items():
                assert key==hashlib.sha256(b["actions"].encode()).hexdigest()
                events={e["step"]-1:e for e in b["events"]};meta,states=led.replay(b["actions"],events)
                assert all(b[k]==val for k,val in meta.items())
                for i,(t,e) in enumerate(events.items()):
                    s=states[t];assert all(s[k]==e[k] for k in ("position","previous","stock","gauge","chosen")) and s["next"]==e["observed_next"]
                    assert bool(i)==e["prior_deviation"];c["interventions"]+=1
                c["physical_routes"]+=1;c["steps"]+=b["steps"]
            c["policy_episodes"]+=len(r["chosen"]);a=r["routes"][r["chosen"][chosen]];b=r["routes"][r["chosen"]["wave9"]]
            tier[row["tier"]]["wave9"]+=b["outcome"]=="SUCCESS";tier[row["tier"]][chosen]+=a["outcome"]=="SUCCESS"
            if a["events"]:
                src=env(row);old=(None,None);truth="".join(s.replace("A",".") for s in row["grid"]).encode();trace=[]
                events={e["step"]-1:e for e in a["events"]}
                limit=max(max(events)+1,min(len(a["actions"]),min(events)+7));first=min(events)
                for t,act in enumerate(a["actions"][:limit]):
                    v=src.view
                    if t in events or first<t<=first+6:
                        h=evaluate(truth,v,old,Footprint(v));original=[list(src.level.start),t,a["actions"][:t]]
                        key="before" if t<=first else "after";changes[key+"_observations"]+=1
                        changes[key+"_original_w9"]+=original in h["matches"];changes[key+"_some_w9"]+=bool(h["matches"])
                        changes[key+"_actual_time_in_bound"]+=t<=6
                        trace.append(dict(step=t+1,changed=t in events,prior_changed=t>first,original_W9=original in h["matches"],
                                          some_W9=bool(h["matches"]),generator_original=original[:2] in h["pairs"],
                                          scan_original=original[:2] in h["free"],applicability=h["state"]))
                    old=step(src,int(act))
                _,bs=led.replay(b["actions"][:first+1],[first],terminal=False)
                effects[stage].append(dict(name=row["name"],geometry=row["geometry"],w9=b["outcome"],candidate=a["outcome"],
                    steps=[b["steps"],a["steps"]],services=[b["first"],a["first"]],event=a["events"][0],
                    baseline_next=bs[first]["next"],true_grid_history=trace))
        groups[stage]=c;post[stage]=changes;tiers[stage]=tier
    write(HERE/"audit.json",dict(training=counts,physical=groups,prior=len(prior),fresh=len(seen),training_unique=len(training),
                                 self_generated=post,tiers=tiers,freeze=sha(HERE/"freeze.json")))
    write(HERE/"physical-cases.json",dict(primary=chosen,stages=effects))
    print("independent physical audit",counts,{s:dict(c) for s,c in groups.items()},flush=True)
if __name__=="__main__":main()
