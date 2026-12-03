"""Extra bank with one actual forced capacity action, followed only by the original W9."""
from collections import Counter
import json
from pair_common import HERE,env,step,Status,q9,read,write,sha,snapshot
from paired import MODES,original,applicable,assess
from physical import store_query

def journey(row,force=None):
    e=env(row);old=(None,None);word=[];first=None;types=set();sites=set();events=[]
    while e.status is Status.RUNNING:
        v=e.view;own=int(q9(v,old).argmax());t=len(word);a=own
        if force is not None:
            if t<force["step"]:assert own==int(force["prefix"][t])
            if t==force["step"]:
                assert snapshot(v)==force["view"] and old==force["previous"];a=force["alternative"]
        elif t<128 and len(types)<2 and v.position not in sites:
            q=original(v,old,own)
            if q is not None:
                alt,margin,_=q;assert alt!=own;sites.add(v.position);inside=applicable(v,old)
                data=assess(v,old,own) if inside else None;key=store_query("causal",v,old,data) if data else None
                events.append(dict(step=t,position=list(v.position),view=snapshot(v),previous=old,prefix="".join(word),own=own,alternative=int(alt),
                                   margin=margin,applicable=inside,key=key,policy_actions={m:data["fields"][m]["selected"] if data else own for m in MODES[1:]}))
        old=step(e,a);word.append(str(a));x,y=e.position;s=e.level.grid[y][x]
        if s in "FR":first=first or [e.steps,s];types.add(s)
    return dict(actions="".join(word),steps=e.steps,outcome=e.status.name,end=[list(e.position),e.fuel,e.health],first=first,both=len(types)==2),events

def single(row):
    base,events=journey(row);original_ids=set()
    if events:original_ids.add(0)
    if len(events)>1:original_ids.add(max(range(1,len(events)),key=lambda i:events[i]["margin"]))
    branches=[]
    for i,event in enumerate(events):
        if i not in original_ids and not event["applicable"]:continue
        branch=journey(row,event)[0];branches.append(dict(event=event,source_rule=i in original_ids,trip=branch))
    return dict(name=row["name"],geometry=row["geometry"],initial=[row["fuel"],row["health"]],baseline=base,total_candidates=len(events),
                offered=[dict(step=e["step"],position=e["position"],own=e["own"],alternative=e["alternative"],margin=e["margin"],applicable=e["applicable"]) for e in events],
                branches=branches)

def main():
    from seal import verify
    verify();bank=HERE/"causal.jsonl";assert sha(bank)==read(HERE/"banks.json")["banks"]["causal"]["sha"]
    out={};records=[];stats=Counter()
    for row in map(json.loads,bank.read_bytes().splitlines()):
        p=HERE/"causal-trips"/(row["name"]+".json")
        if not p.exists():write(p,single(row))
        z=read(p);records.append([row["name"],row["geometry"],sha(p)]);stats["ordinary_episodes"]+=1
        stats["original_distinct_proposals"]+=z["total_candidates"];stats["forced_episodes"]+=len(z["branches"]);base=z["baseline"]["outcome"]=="SUCCESS"
        stats["baseline_successes"]+=base
        for b in z["branches"]:
            e=b["event"];delta=int(b["trip"]["outcome"]=="SUCCESS")-int(base)
            for cohort in ("all-tested",*(["source-rule"] if b["source_rule"] else []),*(["applicable"] if e["applicable"] else [])):
                c=out.setdefault(cohort,Counter());c["events"]+=1;c["true_rescue"]+=delta>0;c["true_loss"]+=delta<0
                for m in MODES[1:]:
                    chosen=e["policy_actions"][m]==e["alternative"];c[m+"/accepted"]+=chosen
                    c[m+"/rescue"]+=chosen and delta>0;c[m+"/loss"]+=chosen and delta<0
        if len(records)%10==0:print("supplement",len(records),stats,flush=True)
    write(HERE/"causal-result.json",dict(stats=stats,cohorts=out,records=records,seed=893348103))
    print("additional one-action terminal checks",stats,out,flush=True)
if __name__=="__main__":main()
