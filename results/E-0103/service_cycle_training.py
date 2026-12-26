"""Влияние локальной и всей свёртки либо признаков прошлого движения на выход из циклов."""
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
from service_cycle44 import OUT as TRIAL,LEADER
from service_leaf_training import policy

OUT=HERE/"cycle44-training"
ARMS={"local":list(range(512,544)),"memory":list(range(544)),"previous":list(range(615,627))}
BETA=8


@contextmanager
def restrict(arm):
    with patch.object(base,"COLUMNS",ARMS[arm]),patch.object(base,"PARENT",LEADER),patch.object(base,"OUT",OUT):
        yield


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),columns=ARMS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","service_window_training.py","service_window_returns.py",
             "service_cycle44.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        beta=BETA,batch=96,steps=STEPS,lr=.0001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Select native positive forks and first-period/pre-cycle forks after actual greedy 44 rides. Draw 48 observations each from successes and cycles uniformly, paired across arms. Distill all eight original greedy continuation returns using the same offline objective as phase 92 at beta 8. Only input columns to first 128 units change. Compare spatial features at current cell, all spatial features, and previous move and moved indicators. No new inputs, masks or policy edits at inference. Joint held40/d32/d16/earlier and best dev/stage/earlier triplets. Transfer with GRPO updating the same respective columns, paired with direct online controls from the identical 44. If any online score beats 44, repeat best and its direct or prepared counterpart with new seed through best result. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)


@torch.no_grad()
def load():
    assert read(TRIAL/"registration.json")["actor"]==digest(LEADER/"weights.pt")
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    features=[]
    rewards=[]
    actions=[]
    won=[]
    for f,h in read(TRIAL/"result.json")["files"].items():
        path=TRIAL/f
        assert digest(path)==h
        for z in read(path):
            row=rows[z["task"]]
            assert "train" in row["name"]
            j=z["step"]
            tape=z["rides"][z["greedy"]]
            prefix=tape["commands"][:j]
            env=course.CourseRide(row)
            for c in prefix:assert not env.step(int(c))[1]
            assert all(t["name"]==row["name"] and t["commands"].startswith(prefix+str(i)) and
                       (.85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.) for i,t in enumerate(z["rides"]))
            features.append(encode(env.view()))
            rewards.append([t["actual_return"] for t in z["rides"]])
            actions.append(z["greedy"])
            won.append(tape["success"])
    assert len(features)==846 and sum(won)==347
    net=policy(LEADER/"weights.pt","cpu")
    scores=torch.cat([net(*batch(features[i:i+32],"cpu")) for i in range(0,len(features),32)])
    assert scores.argmax(1).tolist()==actions
    values=torch.tensor(rewards,dtype=scores.dtype)
    data={name:x.numpy() for name,x in zip(("grids","geometry","local"),batch(features,"cpu"),strict=True)}
    data.update(action=np.arange(len(features)),reward=np.ones(len(features),np.float32))
    return data,scores,values,[np.flatnonzero(np.asarray(won)==v) for v in (0,1)]


def draw(rng,opts,bounds):
    return np.concatenate([rng.choice(ids,48) for ids in opts])


def check():
    torch.set_num_threads(1)
    data,q,r,opts=load()
    t=target(q,r,BETA)
    assert torch.allclose(t.sum(1),torch.ones(len(q)))
    assert torch.all((t*r).sum(1)>=(target(q,r,0)*r).sum(1)-1.e-6)
    idx=draw(np.random.default_rng(SEED),opts,None)
    assert np.isin(idx[:48],opts[0]).all() and np.isin(idx[48:],opts[1]).all()
    changed={}
    for arm,columns in ARMS.items():
        with restrict(arm):
            net=base.limit(policy(LEADER/"weights.pt","cpu"))
            optimizer=torch.optim.Adam(net.parameters(),lr=.0001)
            y=net(*base.inputs(data,idx,"cpu"))
            objective(y,t[idx]).backward()
            optimizer.step()
            n=base.diff(base.state(LEADER),net.state_dict())
            assert 0<n<=128*len(columns)
            changed[arm]=n
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),rows=len(t),changed=changed,
        improved_targets=int((r[torch.arange(len(t)),t.argmax(1)][opts[0]]>0).sum()),
        gradient=digest(HERE/"window-returns/check.json")))
    print(read(OUT/"check.json"),flush=True)


def nominate(check):
    data,q,r,opts=load()
    held=read(FOLDER/"probe.json")
    results=[]
    t=target(q,r,BETA).to("cuda")
    def loss(logits,ids,weights):return objective(logits,t[ids])
    for step in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(common=check["registration"],arm=arm,check=digest(OUT/"check.json")))
            with restrict(arm),patch.object(prep,"Navigator",base.restricted),patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",LEADER),patch.object(prep,"draw",draw),patch.object(prep,"objective",loss):
                p=prep.train("warm",step,data,opts,None,held)
                changed=base.diff(base.state(LEADER),base.state(dest/"models/warm"/str(step)))
                assert 0<changed<=128*len(ARMS[arm])
            results.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],changed=changed,
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    def scores(b):
        return tuple(sum(p[k] for p in results if p["step"]==b) for k in ("native","d32","d16"))+(-b,)
    joint=max(STEPS,key=scores)
    best=max(results,key=lambda p:(p["dev"],p["stage"],-p["step"]))["step"]
    nominees={f"cycle44-{arm}-0":dict(arm=arm,step=0,weights=digest(LEADER/"weights.pt")) for arm in ARMS}
    for b in dict.fromkeys((joint,best)):
        for p in results:
            if p["step"]==b:nominees[f'cycle44-{p["arm"]}-{b}']=p
    course.register(OUT/"nominations.json",dict(points=results,joint=joint,selected_dev=best,nominees=nominees))


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"related44/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    nominate(check)
    obj=read(OUT/"nominations.json")
    nominees=obj["nominees"]
    results=[]
    for b in ONLINE:
        for tag,p in nominees.items():
            with restrict(p["arm"]):results.append(base.online(tag,p,b,SEED))
            if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    repeat=[]
    if best["dev"]>44:
        selected=nominees[best["origin"]]
        for b in ONLINE:
            for tag,p in nominees.items():
                if p["arm"]==selected["arm"] and p["step"] in (0,selected["step"] or obj["joint"]):
                    with restrict(p["arm"]):repeat.append(base.online(tag,p,b,SEED+1))
                    if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
