from common import HERE,FRESH,read,write,sha,split
from ledger import fingerprint,Ledger
from collections import Counter,defaultdict
import hashlib
import json

def main():
    read_budget=read(HERE/"fit-freeze.json")["budget"]
    manifest=read(HERE/"train-manifest.json");folds={s:set() for s in ("train","validation","held")};stats=Counter()
    for name,geo,s,family in manifest["records"]:
        assert split(geo)==s and geo not in folds[s];folds[s].add(geo)
    for path in sorted(FRESH.glob("*.jsonl")):
        if path.name.startswith("train-"):assert sha(path)==manifest["sources"][path.name]
        for line in path.read_bytes().splitlines():
            row=json.loads(line);g=row["geometry"];assert g==fingerprint(row["grid"])
            if path.name.startswith("valid-"):
                assert g not in folds["held"];folds["held"].add(g)
                v=read(HERE/"validation"/(row["name"]+".json"));assert v["geometry"]==g
                for state in v["states"]:
                    for mode,m in state["models"].items():
                        st=m["stats"];assert st[0]==read_budget and 0<=st[6]<=st[5]<=st[2]<=st[1]<=st[0]
                        assert st[7]<=st[15] and st[15]==st[6]*(1 if state["step"]==0 else 2)
                    stats["held_observations"]+=1
            else:assert g in folds[split(g)]
    assert len(folds["held"])==800 and not(folds["train"]&folds["validation"] or folds["validation"]&folds["held"] or folds["train"]&folds["held"])
    past=set((HERE/"excluded.txt").read_text().splitlines());assert set.union(*folds.values())<=past
    seen=set();picked=read(HERE/"freeze.json")["primary"];effects={};bankinfo={}
    terminal=read(HERE/"terminal-manifest.json");outcomes=Counter()
    for name,g,checksum in terminal["records"]:
        p=HERE/"terminal"/(name+".json");assert sha(p)==checksum and g in folds["train"];r=read(p);led=Ledger(r["row"]);t=len(r["prefix"])
        for act,b in r["branches"].items():
            assert b["actions"].startswith(r["prefix"]+act);meta,states=led.replay(b["actions"],[t])
            assert meta["outcome"]==b["outcome"] and meta["steps"]==b["steps"] and meta["end"]==b["end"]
            assert states[t]["previous"]==r["previous"] and states[t]["position"]==r["view"][2] and states[t]["stock"]==r["view"][7:9]
            assert states[t]["gauge"]==r["view"][5:7];outcomes[b["outcome"]]+=1;stats["terminal_directions"]+=1;stats["terminal_actions"]+=b["steps"]
    for stage in ("pick","hold-1","hold-2"):
        p=HERE/(stage+".jsonl");bank=read(HERE/"banks.json");assert sha(p)==bank["banks"][stage]["sha"]
        rows=[json.loads(line) for line in p.read_bytes().splitlines()];new={r["geometry"] for r in rows}
        assert len(new)==100 and new.isdisjoint(past|seen);seen.update(new);tiers=Counter(row["tier"] for row in rows);assert sorted(tiers.values())==[25]*4
        c=Counter();by_tier=defaultdict(Counter);effects[stage]=[]
        for row in rows:
            z=read(HERE/("trips-"+stage)/(row["name"]+".json"));led=Ledger(row)
            assert z["geometry"]==row["geometry"]==fingerprint(row["grid"]) and z["native"]==list(led.start)
            for key,b in z["routes"].items():
                assert hashlib.sha256(b["actions"].encode()).hexdigest()==key
                events={q["step"]-1:q for q in b["events"]};meta,states=led.replay(b["actions"],events)
                assert all(meta[k]==b[k] for k in meta)
                for t,q in events.items():
                    check=states[t];assert all(check[k]==q[k] for k in ("chosen","position","stock","previous","gauge"))
                    assert check["next"]==q["observed_next"] and check["chosen"]!=q["wave9"]
                c["unique_physical_routes"]+=1;c["physical_steps"]+=b["steps"]
            c["policy_episodes"]+=len(z["chosen"])
            a=z["routes"][z["chosen"][picked]];b=z["routes"][z["chosen"]["wave9"]]
            by_tier[row["tier"]]["wave9"]+=b["outcome"]=="SUCCESS";by_tier[row["tier"]][picked]+=a["outcome"]=="SUCCESS"
            if a["events"]:
                t=a["events"][0]["step"]-1
                assert a["actions"][:t]==b["actions"][:t] and a["actions"][t]!=b["actions"][t]
                _,state=led.replay(b["actions"][:t+1],[t],terminal=False)
                effects[stage].append(dict(name=row["name"],geometry=z["geometry"],candidate=a["outcome"],w9=b["outcome"],
                        event=a["events"][0],w9_next=state[t]["next"],first_candidate=a["first"],first_w9=b["first"]))
        bankinfo[stage]=dict(counts=c,tiers=by_tier)
    write(HERE/"effect-cases.json",dict(primary=picked,stages=effects))
    write(HERE/"audit.json",dict(splits={k:len(v) for k,v in folds.items()},counts=stats,training_outcomes=outcomes,
                 prior_fingerprints=len(past),disjoint_fresh=len(seen),physical=bankinfo,freeze=sha(HERE/"freeze.json")))
    print("independent route and geometry audit",stats,bankinfo,flush=True)
if __name__=="__main__":main()
