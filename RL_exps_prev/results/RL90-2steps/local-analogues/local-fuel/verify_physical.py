"""Check every recorded physical action and the independent movement/distance labels."""
from collections import Counter
from common import HERE,env,step,legal,q9,rows,read,write,sha,MOVES
from controller import grammar,Controller
from ledger import Ledger,fingerprint
def main():
    v=read(HERE/"validation.json");choice=read(HERE/"choice.json");c=Counter()
    prior=set((HERE/"excluded.txt").read_text().splitlines());seen=set();maps={}
    for i in range(101,110):
        stage=f"bank-{i}";rs=rows(stage);keys={fingerprint(r["grid"]) for r in rs}
        assert keys=={r["geometry"] for r in rs} and len(keys)==100 and not (prior|seen)&keys
        seen|=keys;maps.update((r["name"],r) for r in rs)
        if i<104:continue
        for row in rs:
            p=read(HERE/("prefixes-"+stage)/(row["name"]+".json"));ledger=Ledger(row)
            events={e["step"]:e for e in p["events"]};_,states=ledger.replay(p["prefix"],events,terminal=False)
            for t,e in events.items():
                s=states[t];assert s["position"]==e["view"][2] and s["stock"]==e["view"][7:9] and s["previous"]==e["old"] and s["gauge"]==e["view"][5:7]
                assert e["decreasing"]==[a for a,x in enumerate(s["labels"][0]) if x==1]
                assert e["legal"]==[a for a,x in enumerate(s["labels"][0]) if x!=-9]
                assert e["own"]==s["chosen"];c["labeled_states"]+=1
    folders=["paired-trips"]+([f"trips-bank-{i}" for i in (101,102)] if v["qualified"] else [])
    for folder in folders:
        assert (HERE/folder).is_dir()
        for path in sorted((HERE/folder).glob("*.json")):
            r=read(path);row=maps[r["name"]];l=Ledger(row)
            for k in ("baseline","treatment"):
                tr=r[k];meta,_=l.replay(tr["actions"]);assert all(meta[x]==tr[x] for x in meta)
                e=env(row);old=(None,None);inter=[];model=Controller(choice["threshold"]) if k=="treatment" and folder!="paired-trips" else None
                for j,ch in enumerate(tr["actions"]):
                    own=int(grammar.parent().adjust(e.view,old).argmax());a=own
                    if model is not None:a=int(model.scores(e.view,old).argmax())
                    elif k=="treatment" and j==r["event"]["step"]:a=r["event"]["alternative"]
                    if a!=own:inter.append(j)
                    assert a==int(ch),(r["name"],k,j,a,ch);old=step(e,a);c["policy_actions"]+=1
                assert tr["interventions"]==inter and tr["outcome"]==e.status.name;c["full_trips"]+=1
    write(HERE/"physical-audit.json",dict(counts=c,branches=folders,fresh=len(seen),excluded=len(prior),
          choice=sha(HERE/"choice.json"),validation=sha(HERE/"validation.json")))
    print("all native physical choices independently replayed",c,flush=True)
if __name__=="__main__":main()
