"""Replay each recorded counterfactual with its own physical start and all native qualifications."""
from collections import Counter,defaultdict
import json
from banks import HERE,RUN,rows,sha,write
from ledger import geometry,replay
from quantify import quantify

def main():
    load=lambda f:json.loads((HERE/f).read_bytes())
    training=load("model.json.fit.json");freeze=load("freeze.json");manifest=load("banks.json")
    assert all(sha(HERE/f)==v for f,v in freeze["files"].items())
    assert all(sha(RUN/f)==v for f,v in freeze["parents"].items())
    past=set((HERE/"excluded-before-budget.txt").read_text(encoding="utf8").split())
    assert sha(HERE/"excluded-before-budget.txt")==manifest["excluded_sha"]
    pool={r["name"]:r for r in rows("fit")}
    registered=load("training-order.json");plan=load("final-order.json")
    counts=Counter();records=[];maps=set()
    for f in training["files"]:
        path=HERE/"fit"/f;assert sha(path)==training["hashes"][f]
        r=json.loads(path.read_bytes());row=pool[r["name"]]
        assert plan["ids"][r["index"]]==r["name"]
        assert row["geometry"]==r["geometry"]==geometry(row["grid"]) and r["geometry"] not in maps
        maps.add(r["geometry"]);counts["fit_maps"]+=1
        assert r["native"]==[row["fuel"],row["health"]]
        if r["budgets"]:assert r["budgets"][0]["delta"]==[0,0]
        screen=plan["measurements"].get(r["name"],{})
        predicted_choices={}
        if r["budgets"] and "own" in screen:
            predicted_choices={(df,dh):a for df,dh,a,_ in screen["perturbed_scores"]}
            assert screen["own"]==r["budgets"][0]["base"]
            counts["screen_native_choices_matched"]+=1
        for b in r["budgets"]:
            assert b["stock"]==[r["native"][i]+b["delta"][i] for i in range(2)]
            assert set(map(int,b["trips"]))==set(r["legal"])
            assert int(b["base"]) in r["legal"] and b["votes"][0]==b["base"]
            delta=tuple(b["delta"])
            if delta in predicted_choices:
                assert b["base"]==predicted_choices[delta]
                counts["screen_shifted_choices_matched"]+=1
            real={**row,"fuel":b["stock"][0],"health":b["stock"][1]}
            for a,t in b["trips"].items():
                assert t["actions"].startswith(a) and t["outcome"]!="RUNNING"
                counts["train_actions"]+=replay(real,t,t["actions"]);counts["train_trips"]+=1
                if b["delta"]!=[0,0]:counts["perturbed_train_trips"]+=1
        records.append(r)
    assert sorted(r["index"] for r in records)==list(range(len(records)))
    by_panel={}
    for key,subset in (("random",[r for r in records if r["index"]<48]),
                       ("public_margin",[r for r in records if 48<=r["index"]<112]),
                       ("sensitivity",[r for r in records if 112<=r["index"]<208]),
                       ("remaining",[r for r in records if r["index"]>=208])):
        if subset:
            data=quantify(subset);data.pop("examples");by_panel[key]=data
    full_surface=quantify(records)
    assert full_surface==load("response-surface.json")
    # A native tie and a reversal are different evidence. Compare nearest-stock preference against true native preference.
    native_transfer=Counter();examples=[]
    for r in records:
        if not r["budgets"]:continue
        native=r["budgets"][0];own=str(native["base"])
        for a,t in native["trips"].items():
            if a==own:continue
            d=int(t["outcome"]=="SUCCESS")-int(native["trips"][own]["outcome"]=="SUCCESS")
            comparisons=[int(b["trips"][a]["outcome"]=="SUCCESS")-int(b["trips"][own]["outcome"]=="SUCCESS") for b in r["budgets"][1:]]
            signal=sum(comparisons);sign=(signal>0)-(signal<0)
            native_transfer[f"near_{sign}_native_{d}"]+=1
            if sign*d<0:
                examples.append(dict(name=r["name"],geometry=r["geometry"],alternative=int(a),base=int(own),
                                     native=d,neighbor_returns=comparisons))
    seen=set();hold={};sampled={}
    for stage in ("pick","hold-1","hold-2"):
        folder=HERE/stage;bank=rows(stage);geom={r["geometry"] for r in bank}
        assert len(geom)==len(bank)==100 and not geom&maps and not geom&seen
        if stage!="pick":
            assert not geom&past and all(n==25 for n in Counter(r["tier"] for r in bank).values())
            assert sha(HERE/(stage+".jsonl"))==manifest["hold"][stage]["sha"]
        seen.update(geom);summary=load(stage+"/summary.json")
        for row in bank:
            log=load(stage+"/"+row["name"]+".json");assert log["geometry"]==row["geometry"]==geometry(row["grid"])
            assert log["native"]==[row["fuel"],row["health"]]
            assert set(log["selected"].values())==set(map(int,log["trips"]))
            assert log["selected"]["wave9"]==max(range(8),key=lambda a:log["wave9_scores"][a])
            for a,t in log["trips"].items():
                assert t["actions"].startswith(a) and t["outcome"]!="RUNNING"
                counts[stage+"_distinct_trips"]+=1;counts[stage+"_distinct_actions"]+=replay(row,t,t["actions"])
            for m,a in log["selected"].items():
                counts[stage+"_policy_trips"]+=1;counts[stage+"_policy_actions"]+=len(log["trips"][str(a)]["actions"])
        hold[stage]=summary;sampled[stage]=dict(geometries=len(geom),tiers=Counter(r["tier"] for r in bank))
    write(HERE/"audit.json",dict(ledger=counts,panels=by_panel,native_transfer=native_transfer,
          native_opposite_examples=examples,qualified=hold,geometry=sampled,
          external_geometry_exclusions=len(past),external_geometry_sha=manifest["excluded_sha"]))
    print("Ledger",counts,flush=True)
if __name__=="__main__":main()
