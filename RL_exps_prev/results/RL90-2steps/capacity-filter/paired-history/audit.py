"""Independent grid physics, public proposal parity and independent full-route score arithmetic."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,math
from copy import copy
from pair_common import HERE,base,history,capacity,env,step,Status,restore,q9,query_key,read,write,sha
from paired import MODES,THRESHOLD,original
from ledger import Ledger,fingerprint

def recalc(info,a,own):
    """Each complete map receives equal mass, then its possible phases receive equal mass."""
    nums={m:[] for m in MODES[1:]};why=Counter()
    for w in info["evidence"]["maps"]:
        hs=w["history"];why["maps"]+=1
        for m,key in (("raw",None),("scan","free"),("policy","matches")):
            if key and not hs[key]:continue
            phases={t[1]%2 for t in hs[key]} if key else {0,1};values=[]
            for phase in phases:
                times=w["times"][phase];best=min(times);pair=[]
                for k in (own,a):
                    t=times[k];score=0.
                    if t<16000:
                        score=.2+.3*math.exp(-min(200,t-best)/6)+.5*int(t==best)
                    pair.append(score)
                values.append(pair)
            nums[m].append([sum(p[k] for p in values)/len(values) for k in (0,1)])
    for m,rows in nums.items():
        z=info["fields"][m];n=len(rows);assert n==z["worlds"]
        ownval,altval=(sum(row[k] for row in rows)/n if n else 0. for k in (0,1))
        assert max(abs(ownval-z["own"]),abs(altval-z["alternative"]),abs((altval-ownval)-z["delta"]))<1e-12
        assert (a if n and altval-ownval>THRESHOLD else own)==z["selected"]
        why[m+"/supported"]+=n>0;why[m+"/accepted"]+=z["selected"]==a
    return why

def check_worlds(info,v,old,c):
    w=len(v.memory[0]);x,y=v.position;goal=(x+v.dx,y+v.dy);dx,dy=v.last_move.value if v.moved else (0,0)
    previous=x-dx,y-dy
    for data in info["evidence"]["maps"]:
        flat=data["flat"];assert hashlib.sha256(flat.encode()).hexdigest()==data["sha"]
        grid=tuple(flat[i:i+w] for i in range(0,len(flat),w))
        assert all(a=="?" or a==b for aa,bb in zip(v.memory,grid) for a,b in zip(aa,bb))
        world=base.Environment(base.Level("verified measurement",grid,v.position,goal,v.fuel,v.health))
        assert all(world._lengths[k][v.position]==current and world._lengths[k][previous]==pr for k,current,pr in zip("FR",(v.fuel_distance,v.repair_distance),old))
        c["full_gauge_checks"]+=1
        for start,t,word in data["history"]["matches"]:
            e=copy(world);e.level=base.Level("verified previous W9",grid,tuple(start),goal,v.fuel+t,v.health+t//2);e.reset();p=(None,None)
            for letter in word:
                actual=int(capacity.parent().adjust(e.view,p).argmax());assert actual==int(letter);p=step(e,actual);c["verified_past_actions"]+=1
            assert e.status is Status.RUNNING and e.view==v and p==old;c["verified_hypotheses"]+=1

def main():
    freeze=sha(HERE/"freeze.json");prior=set((HERE/"excluded.txt").read_text().splitlines());seen=set();counts=Counter();groups={};cases={};interpret={}
    for stage in ("hold-1","hold-2","causal"):
        path=HERE/(stage+".jsonl");assert sha(path)==read(HERE/"banks.json")["banks"][stage]["sha"]
        rows=list(map(json.loads,path.read_bytes().splitlines()));keys={r["geometry"] for r in rows};assert len(keys)==100 and keys.isdisjoint(prior|seen)
        seen.update(keys);c=Counter();qcache={};cs=[];hist=Counter()
        for p in (HERE/("observations-"+stage)).glob("*.json"):
            info=read(p);v=restore(info["view"]);old=tuple(info["previous"]);assert query_key(v,old)==p.stem
            own=int(q9(v,old).argmax());pro=original(v,old,own);a=int(pro[0])
            assert (own,a)==(info["own"],info["alternative"]) and abs(pro[1]-info["proposal_margin"])<1e-12
            c.update(recalc(info,a,own));check_worlds(info,v,old,c);qcache[p.stem]=info;c["public_offers"]+=1
        for row in rows:
            assert row["geometry"]==fingerprint(row["grid"]);led=Ledger(row)
            if stage=="causal":
                z=read(HERE/"causal-trips"/(row["name"]+".json"));basepath=z["baseline"];indices={b["event"]["step"] for b in z["branches"]}
                meta,states=led.replay(basepath["actions"],indices);assert all(meta[k]==v for k,v in basepath.items() if k not in ("actions",))
                c["native_actions"]+=len(basepath["actions"]);c["terminal_trips"]+=1;seenpos=set()
                for ev in z["offered"]:
                    assert tuple(ev["position"]) not in seenpos;seenpos.add(tuple(ev["position"]))
                selected=([z["offered"][0]] if z["offered"] else [])+([max(z["offered"][1:],key=lambda t:t["margin"])] if len(z["offered"])>1 else [])
                assert {s["step"] for s in selected}=={b["event"]["step"] for b in z["branches"] if b["source_rule"]}
                for b in z["branches"]:
                    ev=b["event"];trip=b["trip"];t=ev["step"];state=states[t]
                    assert ev["prefix"]==basepath["actions"][:t] and trip["actions"][:t+1]==ev["prefix"]+str(ev["alternative"])
                    assert state["position"]==ev["view"][2] and state["stock"]==ev["view"][7:9] and state["gauge"]==ev["view"][5:7] and state["previous"]==ev["previous"]
                    meta,_=led.replay(trip["actions"]);assert all(meta[k]==v for k,v in trip.items() if k!="actions")
                    c["forced_trips"]+=1;c["terminal_trips"]+=1;c["native_actions"]+=len(trip["actions"])
                    if ev["key"]:assert ev["own"]==qcache[ev["key"]]["own"] and ev["alternative"]==qcache[ev["key"]]["alternative"]
                continue
            z=read(HERE/("trips-"+stage)/(row["name"]+".json"));c["policy_episodes"]+=len(z["chosen"])
            computed={};flat="".join(s.replace("A",".") for s in row["grid"]).encode()
            for h,tr in z["routes"].items():
                assert h==hashlib.sha256(tr["actions"].encode()).hexdigest()
                indices={ev["step"]-1 for ev in tr["offers"]};meta,states=led.replay(tr["actions"],indices)
                assert all(tr[k]==x for k,x in meta.items());c["native_actions"]+=tr["steps"];c["terminal_trips"]+=1;overrides=[]
                for ev in tr["offers"]:
                    st=states[ev["step"]-1];assert st["gauge"]==ev["readings"] and st["next"]==ev["next"] and st["previous"]==ev["previous"]
                    assert st["stock"]==ev["stock"] and st["position"]==ev["position"] and st["chosen"]==ev["chosen"]
                    offer=qcache[ev["key"]];assert offer["own"]==ev["own"] and ev["prior_intervention"]==bool(overrides)
                    for m in [m for m,q in z["chosen"].items() if q==h]:
                        assert ev["chosen"]==(offer["own"] if m=="wave9" else offer["fields"][m]["selected"])
                        if m in ("wave9","policy"):
                            if ev["key"] not in computed:
                                v=restore(offer["view"]);computed[ev["key"]]=history.evaluate(flat,v,tuple(offer["previous"]),history.Footprint(v))
                            truth=computed[ev["key"]];target=[list(led.source),ev["step"]-1,tr["actions"][:ev["step"]-1]]
                            tag=m+("/after" if overrides else "/before")
                            hist[tag+"/offers"]+=1;hist[tag+"/true_history"]+=target in truth["matches"];hist[tag+"/some_history"]+=bool(truth["matches"])
                            hist[tag+"/time_outside"]+=target[1]>6
                    if ev["chosen"]!=ev["own"]:overrides.append(ev["step"])
                assert overrides==tr["interventions"]
            b=z["routes"][z["chosen"]["wave9"]]
            for m in MODES[1:]:
                tr=z["routes"][z["chosen"][m]]
                if not tr["interventions"]:continue
                t=tr["interventions"][0]-1;ev=next(o for o in tr["offers"] if o["step"]==t+1);assert b["actions"][:t]==tr["actions"][:t]
                _,d=led.replay(b["actions"][:t+1],[t],terminal=False);offer=qcache[ev["key"]]
                cs.append(dict(method=m,name=row["name"],geometry=row["geometry"],tier=row["tier"],step=t+1,
                         w9=b["outcome"],result=tr["outcome"],first=[b["first"],tr["first"]],steps=[b["steps"],tr["steps"]],
                         event=ev,baseline_next=d[t]["next"],support={s:offer["fields"][s]["worlds"] for s in MODES[1:]},
                         delta={s:offer["fields"][s]["delta"] for s in MODES[1:]},later_interventions=tr["interventions"][1:]))
        groups[stage]=c;counts.update(c);cases[stage]=cs;interpret[stage]=hist
    write(HERE/"audit.json",dict(prior=len(prior),fresh=len(seen),counts=counts,stages=groups,actual_hidden_histories=interpret,freeze=freeze))
    write(HERE/"changed-trips.json",dict(stages=cases));print("separate physical audit",counts,flush=True)
if __name__=="__main__":main()
