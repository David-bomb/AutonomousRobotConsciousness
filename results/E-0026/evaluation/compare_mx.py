"""Reconcile MX development trajectories, antithetic returns and physical choices offline."""
from collections import defaultdict, Counter
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
sys.path.insert(0,str(arm.parent/"E-0025/evaluation"))
from repeat_dev import sha, paired, rows, keyed, save

ev=arm/"evaluation/MX06-dev-replay"
end=keyed(rows(ev/"outcomes.jsonl"))
controls={s:keyed(rows(r/s/"episodes.jsonl")) for s in ("MX00","MX01","MX03","MX04","MX05")}
arch=keyed(rows(arm.parent/"E-0020/itinerary/runs/I02/rl-08.jsonl"))
assert not paired(arch,controls["MX00"])["changed"]
pairs={s:paired(v,end) for s,v in controls.items()}
train=[v for part in ("MX02P","MX02T") for v in rows(r/part/"episodes.jsonl")]
bank=arm.parent/"E-0020/train-extra/train.jsonl"
assert sha(bank)=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
assert {t["name"] for t in train}<={v["name"] for v in rows(bank)}
groups=defaultdict(list)
for t in train:
    assert len(t["moves"])==t["steps"] and t["reward"]==t["success"]-.0005*min(t["steps"],150)
    groups[t["step"],t["pair"],t["sign"]].append((t["name"],t["reward"]))
records=rows(r/"MX02P/updates.jsonl")+rows(r/"MX02T/updates.jsonl")
assert len(train)==480 and len(groups)==96 and len(records)==12
differences=0
for v in records:
    for pair in range(4):
        sides=[groups[v["step"],pair,sign] for sign in (1,-1)]
        assert [n for n,_ in sides[0]]==[n for n,_ in sides[1]] and len(sides[0])==5
        rewards=[np.mean([z for _,z in side]) for side in sides]
        assert np.allclose(rewards,v["returns"][pair],atol=1.e-12,rtol=0)
        differences+=int(abs(rewards[0]-rewards[1])>1.e-12)
panel=np.load(r/"MX02P/panel.npz",allow_pickle=False)
x=torch.from_numpy(panel["x"])
cmd=torch.from_numpy(panel["commands"]).long()
def projection(file):
    p=torch.load(file,weights_only=True,map_location="cpu")
    prior=5*(torch.stack((x[:,0],x[:,8],x[:,5]+x[:,6]),dim=-1)-p["threshold"])
    h=torch.tanh(F.linear(x,p["hidden.weight"],p["hidden.bias"]))
    scores=prior+F.linear(x,p["linear.weight"])+F.linear(h,p["output.weight"],p["output.bias"])
    best,j=scores.max(-1)
    command=cmd.gather(1,(j+1)[:,None]).flatten()
    base=cmd[:,0]
    prob=best.sigmoid()[:,None]
    mixture=(1-prob)*F.one_hot(base,8)+prob*F.one_hot(command,8)
    return torch.where(best>0,command,base),mixture
steps=[r/"MX02P/input.pt",r/"MX02P/step-01.pt"]+[r/"MX02T"/f"step-{n:02}.pt" for n in range(2,13)]
pilot=torch.load(steps[1],weights_only=True,map_location="cpu")
resume=torch.load(r/"MX02T/input.pt",weights_only=True,map_location="cpu")
assert all(torch.equal(value,resume[k]) for k,value in pilot.items())
physical=[]
for i,(l,h) in enumerate(zip(steps,steps[1:])):
    a,p=projection(l)
    b,q=projection(h)
    row=dict(step=i+1,changed=int((b!=a).sum()),prob_delta=float((q-p).abs().max()))
    assert row["changed"]==records[i]["changed_physical"] and abs(row["prob_delta"]-records[i]["max_probability_delta"])<1.e-6
    physical.append(row)
losses=[v for v in pairs["MX01"]["maps"] if v["before"]=="SUCCESS" and v["after"]!="SUCCESS"]
first={}
for v in losses:
    j=v["first_diff"]-1
    n=v["name"]
    first[n]={"earlier_expert":controls["MX01"][n]["experts"][j],"frozen_expert":controls["MX03"][n]["experts"][j]}
save(ev/"comparison.json",dict(pairs=pairs,first_losses=first,train_episodes=len(train),unique_train=len({t["name"] for t in train}),
     train_success=sum(t["success"] for t in train),antithetic_pairs=len(groups)//2,unequal_pair_returns=differences,
     panel_states=len(x),physical=physical,stage_sha256={str(s.relative_to(r)):sha(s) for s in steps}))
print([(k,v["n_before"],v["gained"],v["lost"],v["changed"]) for k,v in pairs.items()],first,physical[0],physical[-1],differences)
