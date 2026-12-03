"""Verify stored O-v3 actions, splits, calibration, RL and frozen-source dependencies offline."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
import torch

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
ev=arm/"evaluation"
sys.path.insert(0,str(arm.parent/"E-0025/evaluation"))
from repeat_dev import rows, keyed, sha, save, paired
def obj(path):
    return json.loads(path.read_bytes())
def weights(file):
    return torch.load(r/file,weights_only=True,map_location="cpu")
def sig(t):
    return tuple(t[k] for k in ("moves","steps","status","refuels","repairs"))
def address(t):
    return t["alternative" if t["switched"] else "original"][0]

groups=obj(r/"O08d-split.json")
ordered=obj(ev/"start-split.json")["hash_ordered_names"]
assert all(hashlib.sha256(("\n".join(g)+"\n").encode()).hexdigest()==ordered[k] for k,g in groups.items())
assert sha(r/"O08d-split.json")==obj(r/"O08d-split-sha.json")["sha256"]
samples=rows(r/"O08d-train.jsonl")
assert sha(r/"O08d-train.jsonl")==obj(r/"O08d-counts.json")["data_sha"]
for k in ("fit","cal"):
    assert [v["name"] for v in samples if v["split"]==k]==groups[k]
net=weights("start-sup.pt")
def rank(x):
    p=torch.tensor(x,dtype=torch.float32)
    state=p
    for i in ("0","2","4"):
        state=torch.nn.functional.linear(state,net["outcome.gate."+i+".weight"],net["outcome.gate."+i+".bias"])
        if i!="4":
            state=state.relu()
    z=((torch.cat((p,state))-net["center"])/net["scale"]).clamp(-4,4)
    return torch.nn.functional.linear(z,net["rank.weight"],net["rank.bias"]).item()
labels={k:Counter() for k in ("fit","cal")}
cal=[]
for v in samples:
    f,b=v["factual"],v["branch"]
    assert len(f["moves"])==f["steps"] and f["success"]==int(f["status"]=="SUCCESS")
    if b:
        assert b["steps"]==len(b["moves"]) and b["success"]==int(b["status"]=="SUCCESS")
        assert int(b["moves"][0])==v["alternative"][1]!=v["original"][1]==int(f["moves"][0])
        labels[v["split"]][b["success"]-f["success"]]+=1
    if v["split"]=="cal":
        cal.append((rank(v["x"]) if b else float("-inf"),f["success"],b["success"] if b else f["success"]))
scores=[]
for row in rows(r/"O09s-cal.jsonl"):
    th=row["threshold"]
    score=sum(b if x>th else a for x,a,b in cal)
    n=sum(x>th for x,_,_ in cal)
    assert score==row["success"] and n==row["switches"]
    scores.append((score,-n,th))
assert max(scores)[-1]==obj(r/"O09s-selected.json")["threshold"]

control=keyed(rows(arm.parent/"E-0021/conditional/runs/G05-u12-dev.jsonl"))
tags=("O08b","O09s","O10-u04","O10-u08","O10-u12","O11p")
traces={t:keyed(rows(r/(t+"-dev.jsonl"))) for t in tags}
assert all(set(v)==set(control) for v in traces.values())
for name,b in traces["O08b"].items():
    assert sig(b)==sig(control[name])
    by_address={}
    for stage,lookup in traces.items():
        t=lookup[name]
        assert int(t["moves"][0])==t["alternative" if t["switched"] else "original"][1]
        same=by_address.setdefault(address(t),sig(t))
        assert same==sig(t)
totals={s:{"success":sum(t["success"] for t in lookup.values()),"switched":sum(t["switched"] for t in lookup.values()),
   "disputed":sum(t["alternative"] is not None for t in lookup.values())} for s,lookup in traces.items()}
winner=max(tags[2:5],key=lambda t:totals[t]["success"])
assert winner==obj(r/"O10-selected.json")["tag"]
assert sha(r/(winner+".pt"))==sha(r/"start-frozen.pt")==obj(r/"O10-selected.json")["sha256"]
contrasts={a+" -> "+b:paired(traces[a],traces[b]) for a,b in (("O08b","O09s"),("O09s",winner),("O11p",winner),("O08b","O11p"))}
frozen=weights("outcome-sup.pt")
for stage in ("start-before.pt","start-sup.pt","start-frozen.pt"):
    active=weights(stage)
    assert all(torch.equal(active["outcome."+k],v) for k,v in frozen.items())
train=rows(r/"O10-train.jsonl")
assert [t["name"] for t in train]==groups["rl"]
by_update=Counter()
delta=Counter()
for t in train:
    if not t["switched"]:
        assert sig(t)==sig(t["control"])
    else:
        assert t["moves"][0]!=t["control"]["moves"][0]
    advantage=t["success"]-t["control"]["success"]
    delta[advantage]+=1
    by_update[t["update"]]+=int(advantage!=0)
updates=rows(r/"O10-updates.jsonl")
assert all(t["nonzero"]==by_update[t["update"]] for t in updates)
first=next(t for t in updates if t["norm"]>0)
panel=obj(r/"O10m-summary.json")
assert panel["step"]==first["update"] and panel["maps"]==len(train)
assert abs(first["probability_delta"]-panel["batch_max_probability_change"])<1.e-6
result=dict(ordered_split=ordered,calibration=scores,labels=labels,dev=totals,selection=winner,contrasts=contrasts,
    weights_sha=sha(r/"start-frozen.pt"),train_effect=delta,changed_updates=sum(t["norm"]>0 for t in updates),
    first_update=first["update"],panel_summary=panel["total_flips"],frozen_tensors=len(frozen),
    referenced_trajectories={t:sha(r/(t+"-dev.jsonl")) for t in tags})
save(ev/"start-independent.json",result)
print(totals,delta,first["update"],result["changed_updates"])
