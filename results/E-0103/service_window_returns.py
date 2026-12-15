"""Перенос результатов восьми реальных продолжений в одну сеть с обычным входом."""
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
from service_window_training import PARENT,STEPS,ONLINE,TARGET
from service_window_trial import OUT as TRIAL
from service_leaf_training import policy,inputs

OUT=HERE/"window-returns"
ARMS=(2,8,32)


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(PARENT/"weights.pt"),columns=base.COLUMNS,
        source=digest(TRIAL/"result.json"),paired=digest(base.OUT/"registration.json"),train=digest(FOLDER/"train.json"),
        held=digest(FOLDER/"probe.json"),code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","service_window_training.py","service_window_trial.py",
             "service_leaf_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        beta=ARMS,batch=96,steps=STEPS,lr=.0001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="First service-choice window on all 739 originally encountered native train maps. Real terminal returns R for each physical action after the same actual prefix followed by the frozen original greedy actor. Offline distillation target softmax(original logits / .25 + beta R). Uniform map sampling, one categorical cross entropy. Identical F/R columns and joint nomination as phase 91. No counterfactual query at inference. Direct online original control reuses phase 91. New online seed for best triplet and control above 43. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)


@torch.no_grad()
def load():
    assert read(TRIAL/"registration.json")["actor"]==digest(PARENT/"weights.pt")
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    features=[]
    rewards=[]
    actions=[]
    for f,h in read(TRIAL/"result.json")["files"].items():
        path=TRIAL/f
        assert digest(path)==h
        for tid,z in read(path).items():
            row=rows[tid]
            assert "train" in row["name"]
            j=z["step"]
            tape=z["rides"][z["greedy"]]
            prefix=tape["commands"][:j]
            env=course.CourseRide(row)
            for c in prefix:assert not env.step(int(c))[1]
            v=env.view()
            assert any(c in "FR" for s in v.window for c in s)
            assert all(t["name"]==row["name"] and t["commands"].startswith(prefix+str(i)) and
                       (.85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.) for i,t in enumerate(z["rides"]))
            features.append(encode(v))
            rewards.append([t["actual_return"] for t in z["rides"]])
            actions.append(z["greedy"])
    assert len(features)==739
    net=policy(PARENT/"weights.pt","cpu")
    scores=torch.cat([net(*batch(features[i:i+32],"cpu")) for i in range(0,len(features),32)])
    assert scores.argmax(1).tolist()==actions
    values=torch.tensor(rewards,dtype=scores.dtype)
    data={name:x.numpy() for name,x in zip(("grids","geometry","local"),batch(features,"cpu"),strict=True)}
    data.update(action=np.arange(len(features)),reward=np.ones(len(features),np.float32))
    return data,scores,values


def objective(q,targets):
    return -((q/.25).log_softmax(1)*targets).sum(1).mean()


def target(q,r,beta):
    return (q/.25+beta*r).softmax(1)


def check():
    torch.set_num_threads(1)
    data,q,r=load()
    assert r.shape==q.shape==(739,8)
    base_p=target(q,r,0)
    idx=torch.arange(len(r))
    greedy=q.argmax(1)
    recover=(r[idx,greedy]==0)&(r.amax(1)>0)
    assert int(recover.sum())==60 and int((r.amax(1)==0).sum())==328
    results={}
    for beta in ARMS:
        t=target(q,r,beta)
        assert torch.isfinite(t).all() and torch.allclose(t.sum(1),torch.ones(len(t)))
        assert torch.equal(t[r.amax(1)==0],base_p[r.amax(1)==0])
        assert ((t*r).sum(1)>=(base_p*r).sum(1)-1.e-6).all()
        basis=q.double().requires_grad_()
        loss=objective(basis,t.double())
        g,=torch.autograd.grad(loss,basis)
        analytic=4*((basis/.25).softmax(1)*t.double().sum(1,keepdim=True)-t.double())/len(t)
        assert torch.allclose(g,analytic,rtol=1.e-10,atol=1.e-12)
        results[str(beta)]=dict(error=float((g-analytic).abs().max().detach()),
            changed_choices=int((t.argmax(1)!=greedy).sum()),rescued_targets=int((r[idx,t.argmax(1)][recover]>0).sum()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),rows=len(t),results=results))
    print(read(OUT/"check.json"),flush=True)


def nominate(check):
    data,q,r=load()
    held=read(FOLDER/"probe.json")
    results=[]
    def sample(rng,opts,bounds):
        return rng.integers(len(q),size=96)
    for step in STEPS:
        for beta in ARMS:
            arm=f"beta{beta}"
            t=target(q,r,beta).to("cuda")
            def loss(logits,ids,weights):return objective(logits,t[ids])
            dest=OUT/arm
            course.register(dest/"registration.json",dict(common=check["registration"],arm=arm,check=digest(OUT/"check.json")))
            with patch.object(prep,"Navigator",base.restricted),patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",PARENT),patch.object(prep,"draw",sample),patch.object(prep,"objective",loss):
                p=prep.train("warm",step,data,None,None,held)
            path=dest/"models/warm"/str(step)
            changed=base.diff(base.state(PARENT),base.state(path))
            assert 0<changed<=2304
            results.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],changed=changed,
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    def scores(b):
        return tuple(sum(p[k] for p in results if p["step"]==b) for k in ("native","d32","d16"))+(-b,)
    joint=max(STEPS,key=scores)
    best=max(results,key=lambda p:(p["dev"],p["stage"],-p["step"]))["step"]
    nominees={}
    for b in dict.fromkeys((joint,best)):
        for p in results:
            if p["step"]==b:nominees[f'winreturn-{p["arm"]}-{b}']=p
    course.register(OUT/"nominations.json",dict(points=results,joint=joint,selected_dev=best,nominees=nominees))


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (base.OUT/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    if not (OUT/"nominations.json").exists():nominate(check)
    nominees=read(OUT/"nominations.json")["nominees"]
    controls=[x for x in read(base.OUT/"complete.json")["outcomes"] if x["origin"]==base.DIRECT]
    assert [x["budget"] for x in controls]==list(ONLINE)
    outcomes=[]
    repeat=[]
    with patch.object(base,"OUT",OUT):
        for b in ONLINE:
            for tag,p in nominees.items():
                outcomes.append(base.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(outcomes,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>43:
            for b in ONLINE:
                direct=dict(step=0,weights=digest(PARENT/"weights.pt"))
                for tag,p in [("winreturn-control",direct),*nominees.items()]:
                    if not p["step"] or p["step"]==best["step"]:
                        repeat.append(base.online(tag,p,b,SEED+1))
                        if TARGET.exists():return
                if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=outcomes,controls=controls,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else:raise SystemExit("Use --check or no arguments")
