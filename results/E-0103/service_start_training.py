"""Подготовить только два признака отсутствия предыдущего хода на реальных учебных стартах."""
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
from service_window_training import ONLINE,TARGET
from service_window_returns import target,objective
from service_start44 import OUT as TRIAL,LEADER
from service_leaf_training import policy

OUT=HERE/"start44-training"
COLUMNS=[623,626]
ARMS=("soft","hard","repeat")
STEPS=(128,512,2048)
BETA=8

@contextmanager
def restrict():
    with patch.object(base,"COLUMNS",COLUMNS),patch.object(base,"PARENT",LEADER),patch.object(base,"OUT",OUT):
        yield

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),columns=COLUMNS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","service_window_training.py","service_window_returns.py",
             "service_start44.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        beta=BETA,batch=96,steps=STEPS,lr=.0001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Only absent-previous-command and absent-result columns (256 weights) may change. These inputs vanish after any physical action, including a collision. Actual first actions on all 960 training starts followed by the same frozen greedy actor. Single cross entropy on either softmax(q/.25+8R), highest original logit among observed successes (keep original soft if none), or same hard target with 16 more frequent examples of rescuable failures in a batch of 96. Joint sampling for other 80. Count exact train outcomes inferred from 8 physical suffixes as a diagnostic only. Choose per arm by native40/d32/d16/earlier. Fresh GRPO restricted to these weights from each chosen snapshot and direct 44, repeat best and direct if online >44 through best threshold, stop on verified online dev>=50. Never modify inference.")
    course.register(OUT/"registration.json",spec)

@torch.no_grad()
def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"]
    assert read(TRIAL/"registration.json")["actor"]==digest(LEADER/"weights.pt")
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    features=[]
    later=[]
    rewards=[]
    actions=[]
    seen=set()
    for f,h in src["files"].items():
        path=TRIAL/f
        assert digest(path)==h
        for tid,z in read(path).items():
            row=rows[tid]
            assert tid not in seen and "train" in row["name"]
            seen.add(tid)
            env=course.CourseRide(row)
            v=env.view()
            assert v.last_move is None and v.moved is None
            assert all(t["name"]==row["name"] and t["commands"].startswith(str(i)) and
                       (.85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.) for i,t in enumerate(z["rides"]))
            features.append(encode(v))
            rewards.append([t["actual_return"] for t in z["rides"]])
            actions.append(z["greedy"])
            if len(later)<128:
                for i in range(8):
                    env=course.CourseRide(row)
                    env.step(i)
                    later.append(encode(env.view()))
    assert seen==set(rows) and len(rows)==960
    net=policy(LEADER/"weights.pt","cpu")
    scores=torch.cat([net(*batch(features[i:i+32],"cpu")) for i in range(0,len(features),32)])
    assert scores.argmax(1).tolist()==actions
    values=torch.tensor(rewards,dtype=scores.dtype)
    data={name:x.numpy() for name,x in zip(("grids","geometry","local"),batch(features,"cpu"),strict=True)}
    data.update(action=np.arange(len(features)),reward=np.ones(len(features),np.float32))
    assert np.all(data["local"][:,[79,82]]==1)
    next_batch=batch(later,"cpu")
    assert torch.all(next_batch[-1][:,[79,82]]==0)
    return data,scores,values,next_batch

def prepare(q,r):
    soft=target(q,r,BETA)
    good=r>0
    anywin=good.any(1)
    best=q.masked_fill(~good,-torch.inf).argmax(1)
    hard=torch.where(anywin[:,None],torch.nn.functional.one_hot(best,8).float(),target(q,r,0))
    rescued=anywin&~good[torch.arange(len(q)),q.argmax(1)]
    assert int(rescued.sum())==read(TRIAL/"result.json")["counts"]["all"]["savable"]>0
    assert torch.equal(hard.argmax(1)[~rescued],q.argmax(1)[~rescued])
    return {"soft":soft,"hard":hard,"repeat":hard},torch.where(rescued)[0].numpy()

def draw(rng,opts,bounds):
    idx=rng.integers(960,size=96)
    extra=rng.choice(opts[0],size=16)
    if opts[1]=="repeat":idx[-16:]=extra
    return idx

def check():
    torch.set_num_threads(1)
    data,q,r,later=load()
    t,selected=prepare(q,r)
    changed={}
    targets={}
    for arm in ARMS:
        assert torch.allclose(t[arm].sum(1),torch.ones(len(q)))
        idx=draw(np.random.default_rng(SEED),(selected,arm),None)
        if arm=="soft":original=idx
        assert np.array_equal(idx[:80],original[:80])
        if arm=="repeat":assert np.isin(idx[-16:],selected).all()
        targets[arm]=int((r[torch.arange(len(q)),t[arm].argmax(1)]>0).sum())
        with restrict():
            net=base.limit(policy(LEADER/"weights.pt","cpu"))
            optimizer=torch.optim.Adam(net.parameters(),lr=.0001)
            old=net(*later).detach()
            y=net(*base.inputs(data,idx,"cpu"))
            objective(y,t[arm][idx]).backward()
            optimizer.step()
            n=base.diff(base.state(LEADER),net.state_dict())
            assert 0<n<=256 and torch.equal(old,net(*later))
            changed[arm]=n
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),rows=len(q),unchanged_after=len(later[0]),
        changed=changed,desired_train_wins=targets,rescuable=len(selected),gradient=digest(HERE/"window-returns/check.json")))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def effect(folder,data,q,r):
    net=policy(folder/"weights.pt","cuda")
    pred=torch.cat([net(*base.inputs(data,np.arange(i,min(i+64,len(q))),"cuda")) for i in range(0,len(q),64)]).cpu().argmax(1)
    prev=q.argmax(1)
    new=r[torch.arange(len(q)),pred]>0
    old=r[torch.arange(len(q)),prev]>0
    return dict(changed_action=int((prev!=pred).sum()),gained=int((new&~old).sum()),lost=int((old&~new).sum()),wins=int(new.sum()))

def nominate(check):
    data,q,r,_=load()
    targets,selected=prepare(q,r)
    held=read(FOLDER/"probe.json")
    results=[]
    for step in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(common=check["registration"],arm=arm,check=digest(OUT/"check.json")))
            t=targets[arm].to("cuda")
            def loss(logits,ids,weights):return objective(logits,t[ids])
            with restrict(),patch.object(prep,"Navigator",base.restricted),patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",LEADER),patch.object(prep,"draw",draw),patch.object(prep,"objective",loss):
                p=prep.train("warm",step,data,(selected,arm),None,held)
                folder=dest/"models/warm"/str(step)
                changed=base.diff(base.state(LEADER),base.state(folder))
                assert 0<changed<=256
            results.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],changed=changed,
                               train_lookup=effect(folder,data,q,r),**{s:p["probe"][s]["wins"] for s in ("native","d32","d16")}))
    nominees={"start44-direct":dict(step=0,weights=digest(LEADER/"weights.pt"))}
    for arm in ARMS:
        p=max((v for v in results if v["arm"]==arm),key=lambda a:(a["native"],a["d32"],a["d16"],-a["step"]))
        nominees[f'start44-{arm}-{p["step"]}']=p
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"margin44-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    nominate(check)
    nominees=read(OUT/"nominations.json")["nominees"]
    results=[]
    repeat=[]
    with restrict():
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(base.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>44:
            for b in ONLINE:
                for tag in dict.fromkeys(("start44-direct",best["origin"])):
                    repeat.append(base.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
