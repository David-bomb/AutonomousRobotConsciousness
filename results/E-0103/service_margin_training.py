"""Парные обновления по одному раннему или неуверенному выбору на родительскую карту."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

import elite_budget_checkpoint as prep
from frontier_data import FOLDER
from policy_impl import batch,encode
from protocol import HERE, SEED,course,digest,read
import service_window_training as base
from service_window_training import STEPS,ONLINE,TARGET
from service_window_returns import target,objective
from service_margin44 import OUT as TRIAL,LEADER
from service_leaf_training import policy

OUT=HERE/"margin44-training"
ARMS={"direction":[546,547],"distances":[548,549,550,551],"walls":[553+7*i for i in range(9) if i!=4]}
PICKS=("first","uncertain")
BETA=8

@contextmanager
def restrict(arm):
    with patch.object(base,"COLUMNS",ARMS[arm]),patch.object(base,"PARENT",LEADER),patch.object(base,"OUT",OUT):
        yield

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),columns=ARMS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","service_window_training.py","service_window_returns.py",
             "service_margin44.py","service_cycle44.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        beta=BETA,batch=96,steps=STEPS,lr=.0001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="One paired training fork per native parent with at least one fork. Compare earliest and least confident (minimum gap). Identical draws of parent. Offline categorical targets from 8 physical continuation returns as phase 92, beta 8. Restrict changes to columns for normalized goal dx/dy, public distances with availability, or window wall bits. For each column set select the paired budget with highest summed native held40/d32/d16/earlier. Carry paired preparation and direct 44 controls into same restricted fresh GRPO. If online >44 repeat that triple to best budget on seed +1, stop on verified online dev>=50. No extra inference inputs.")
    course.register(OUT/"registration.json",spec)

@torch.no_grad()
def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"] and digest(TRIAL/"locations.json")==src["locations"]
    assert read(TRIAL/"registration.json")["actor"]==digest(LEADER/"weights.pt")
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    locations=read(TRIAL/"locations.json")["profiles"]
    assert set(rows)==set(locations) and len(rows)==960
    features=[]
    rewards=[]
    actions=[]
    keys=[]
    pairs={k:{} for k in PICKS}
    for f,h in src["files"].items():
        path=TRIAL/f
        assert digest(path)==h
        for z in read(path):
            tid=z["task"]
            row=rows[tid]
            assert "train" in row["name"]
            j=z["step"]
            tape=z["rides"][z["greedy"]]
            prefix=tape["commands"][:j]
            env=course.CourseRide(row)
            for c in prefix:assert not env.step(int(c))[1]
            assert all(t["name"]==row["name"] and t["commands"].startswith(prefix+str(i)) and
                       (.85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.) for i,t in enumerate(z["rides"]))
            for k in locations[tid]["positions"][str(j)]:
                assert tid not in pairs[k]
                pairs[k][tid]=len(features)
            keys.append(tid)
            features.append(encode(env.view()))
            rewards.append([t["actual_return"] for t in z["rides"]])
            actions.append(z["greedy"])
    assert len(features)==src["total"]["states"] and len(set(keys))==len(pairs[PICKS[0]])>0
    opts={k:np.array([v[tid] for tid in sorted(set(keys))]) for k,v in pairs.items()}
    assert all(len(o)==src["counts"][k]["states"] for k,o in opts.items())
    net=policy(LEADER/"weights.pt","cpu")
    scores=torch.cat([net(*batch(features[i:i+32],"cpu")) for i in range(0,len(features),32)])
    assert scores.argmax(1).tolist()==actions
    values=torch.tensor(rewards,dtype=scores.dtype)
    data={name:x.numpy() for name,x in zip(("grids","geometry","local"),batch(features,"cpu"),strict=True)}
    data.update(action=np.arange(len(features)),reward=np.ones(len(features),np.float32))
    return data,scores,values,opts

def draw(rng,opts,bounds):
    return rng.choice(opts,96)

def check():
    torch.set_num_threads(1)
    data,q,r,opts=load()
    t=target(q,r,BETA)
    assert torch.allclose(t.sum(1),torch.ones(len(q)))
    assert torch.all((t*r).sum(1)>=(target(q,r,0)*r).sum(1)-1.e-6)
    improved={}
    changed={}
    for k,o in opts.items():
        v=r[o]
        win=(v[torch.arange(len(o)),q[o].argmax(1)]>0)
        if k==PICKS[0]:baseline=win
        else:assert torch.equal(win,baseline)
        improved[k]=int(((v[torch.arange(len(o)),t[o].argmax(1)]>0)&~win).sum())
        idx=draw(np.random.default_rng(SEED),o,None)
        for arm,columns in ARMS.items():
            with restrict(arm):
                net=base.limit(policy(LEADER/"weights.pt","cpu"))
                optimizer=torch.optim.Adam(net.parameters(),lr=.0001)
                y=net(*base.inputs(data,idx,"cpu"))
                objective(y,t[idx]).backward()
                optimizer.step()
                n=base.diff(base.state(LEADER),net.state_dict())
                assert 0<n<=128*len(columns)
                changed[arm+"-"+k]=n
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),rows=len(t),parents=len(baseline),
        changed=changed,improved_targets=improved,gradient=digest(HERE/"window-returns/check.json")))
    print(read(OUT/"check.json"),flush=True)

def nominate(check):
    data,q,r,opts=load()
    held=read(FOLDER/"probe.json")
    results=[]
    t=target(q,r,BETA).to("cuda")
    def loss(logits,ids,weights):return objective(logits,t[ids])
    for step in STEPS:
        for arm in ARMS:
            for k in PICKS:
                name=arm+"-"+k
                dest=OUT/name
                course.register(dest/"registration.json",dict(common=check["registration"],arm=name,check=digest(OUT/"check.json")))
                with restrict(arm),patch.object(prep,"Navigator",base.restricted),patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",LEADER),patch.object(prep,"draw",draw),patch.object(prep,"objective",loss):
                    p=prep.train("warm",step,data,opts[k],None,held)
                    changed=base.diff(base.state(LEADER),base.state(dest/"models/warm"/str(step)))
                    assert 0<changed<=128*len(ARMS[arm])
                results.append(dict(arm=name,columns=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],changed=changed,
                                 **{s:p["probe"][s]["wins"] for s in ("native","d32","d16")}))
    nominees={}
    for arm in ARMS:
        def score(b):
            return tuple(sum(p[k] for p in results if p["step"]==b and p["columns"]==arm) for k in ("native","d32","d16"))+(-b,)
        step=max(STEPS,key=score)
        nominees[f"margin44-{arm}-0"]=dict(columns=arm,step=0,weights=digest(LEADER/"weights.pt"))
        for p in results:
            if p["columns"]==arm and p["step"]==step:nominees[f'margin44-{p["arm"]}-{step}']=p
    assert len(nominees)==3*len(ARMS)
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"turn44/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    nominate(check)
    nominees=read(OUT/"nominations.json")["nominees"]
    results=[]
    for b in ONLINE:
        for tag,p in nominees.items():
            with restrict(p["columns"]):results.append(base.online(tag,p,b,SEED))
            if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    repeat=[]
    if best["dev"]>44:
        selected=nominees[best["origin"]]
        for b in ONLINE:
            for tag,p in nominees.items():
                if p["columns"]==selected["columns"]:
                    with restrict(p["columns"]):repeat.append(base.online(tag,p,b,SEED+1))
                    if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
