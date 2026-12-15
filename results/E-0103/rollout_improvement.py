"""Подготовить онлайн-GRPO по реальным исходам всех восьми команд в учебных состояниях."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from family_report import publish
from frontier import probes
from frontier_data import FOLDER
import measure
import night
from native_suffix_probe import PARENT
from policy_impl import Navigator
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, course, digest, read
from replay_leader import replay
from retry_candidates import OUT as BANK
from retry_course import RetrySchedule
from rollout_values import OUT

ARMS=("relative-clip","soft-improvement")
STEPS=(32,128,512,2048)
ONLINE=(4096,16384,65536,131072)
BATCH=64
ETA=.1


def objective(q, old, rewards, arm):
    logp=(q/.25).log_softmax(1)
    if arm=="soft-improvement":
        # Exact solution on the eight actions of max E[Q] - eta KL(policy || donor).
        target=(old+(rewards-rewards.max(1,keepdim=True).values)/ETA).log_softmax(1)
        return (target.exp()*(target-logp)).sum(1).mean()
    p=old.softmax(1)
    shifted=rewards-rewards[:,:1]
    centered=shifted-(p*shifted).sum(1,keepdim=True)
    advantage=centered/((p*centered.square()).sum(1,keepdim=True).sqrt()+1e-4)
    ratio=(logp-old).exp()
    return -(p*torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage)).sum(1).mean()


def register():
    spec=dict(data_registration=digest(OUT/"data-registration.json"),donor=digest(PARENT/"weights.pt"),seed=SEED,
              arms=ARMS,steps=STEPS,batch=BATCH,lr=.000025,eta=ETA,temperature=.25,device="cuda",
              population="All fixed rollout decisions on 960 native training maps. Half a batch uniform across points where donor greedy fails and another first action wins. Half uniform across the entire data. Identical sample indices and fresh Adam for both arms.",
              objectives="Relative-clip: exact old-policy expectation across all eight candidate first commands of population-normalized clipped GRPO surrogate. Soft-improvement: KL from the closed-form improved distribution proportional to old probability times exp(native return / eta). Returns are from the fixed greedy continuation after each first command. Both are offline, one-decision adaptations.",
              selection="Per arm rank by held-native40, d32, d16, lower budget. For online transfer require winner native40>=5 or dev>=25. A preparatory dev>=50 receives precedence within arm, but success for this comparison requires actual subsequent online GRPO, native dev and independent replay.",
              online=dict(group=4,starts=WIDTH,lr=.000025,epochs=2,temperature=.25,budgets=ONLINE,
                          course="shared 720-task original uniform-retry course; count all physical commands; fresh Adam"),
              driver=digest(Path(__file__)),collector=digest(HERE/"rollout_values.py"))
    course.register(OUT/"training-registration.json",spec)
    return spec


def checks(data):
    q=torch.tensor([[.3,-.4,.05,.1,-.04,0.,.09,.15],[.4,.1,.2,.3,-.2,.3,.04,-.2]],dtype=torch.float64,requires_grad=True)
    old=(q.detach()/.25).log_softmax(1)
    flat=torch.ones_like(q)*.91
    r=torch.tensor([[0.,0.,1.,0.,.9,0.,0.,0.],[0.,.94,0.,0.,0.,.92,0.,0.]],dtype=q.dtype)
    err={}
    for arm in ARMS:
        loss=objective(q,old,flat,arm)
        grad=torch.autograd.grad(loss,q)[0]
        assert abs(float(loss.detach()))<1e-12 and grad.abs().max()<1e-12
        calculated=torch.autograd.grad(objective(q,old,r,arm),q)[0]
        p=old.exp()
        if arm=="soft-improvement":
            target=(p*((r-r.max(1,keepdim=True).values)/ETA).exp())
            target=target/target.sum(1,keepdim=True)
            expected=(p-target)/(.25*len(r))
        else:
            mu=(p*r).sum(1,keepdim=True)
            advantage=(r-mu)/((p*(r-mu).square()).sum(1,keepdim=True).sqrt()+1e-4)
            expected=-p*(advantage-(p*advantage).sum(1,keepdim=True))/(.25*len(r))
        torch.testing.assert_close(calculated,expected)
        err[arm]=float((calculated-expected).abs().max())
    old=data["old"]
    rewards=data["returns"]
    assert old.shape==rewards.shape==(len(data["parent"]),8) and np.allclose(np.exp(old).sum(1),1.,atol=1e-6)
    eligible=np.flatnonzero((rewards[np.arange(len(old)),old.argmax(1)]==0)&(rewards.max(1)>0))
    assert len(eligible)==read(OUT/"data.json")["totals"]["correctable"] and len(eligible)>=87
    reg=digest(OUT/"training-registration.json")
    course.register(OUT/"objective-check.json",dict(registration=reg,data=digest(OUT/"data.json"),points=len(old),improvable=len(eligible),
                    error=err,flat_gradient_zero=True))
    return eligible


def prepare(arm,budget,data,eligible,held):
    branch=OUT/"models"/arm
    folder=branch/str(budget)
    if (folder/"summary.json").exists():
        return read(folder/"summary.json")
    folder.mkdir(parents=True,exist_ok=True)
    cfg=dict(arm=arm,budget=budget,registration=digest(OUT/"training-registration.json"),data=digest(OUT/"data.json"))
    course.register(folder/"config.json",cfg)
    net=Navigator().cuda()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
    adam=torch.optim.Adam(net.parameters(),lr=.000025)
    rng=np.random.default_rng(SEED)
    step=0
    sum_loss=0.
    state=branch/"state.pt"
    if state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=False)
        assert ck["arm"]==arm and ck["data"]==cfg["data"] and ck["registration"]==cfg["registration"]
        net.load_state_dict(ck["net"])
        adam.load_state_dict(ck["adam"])
        rng.bit_generator.state=ck["rng"]
        step,sum_loss=ck["step"],ck["sum_loss"]
        assert step<=budget
    while step<budget:
        idx=np.concatenate((rng.choice(eligible,BATCH//2),rng.integers(len(data["parent"]),size=BATCH//2)))
        def tensor(k,dtype):
            return torch.as_tensor(data[k][idx],dtype=dtype,device="cuda")
        q=net(tensor("grids",torch.uint8),tensor("geometry",torch.long),tensor("local",torch.float32))
        loss=objective(q,tensor("old",torch.float32),tensor("returns",torch.float32),arm)
        adam.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        adam.step()
        sum_loss+=float(loss.detach())
        step+=1
        if step%32==0:
            tmp=state.with_suffix(".tmp")
            torch.save(dict(net=net.state_dict(),adam=adam.state_dict(),rng=rng.bit_generator.state,step=step,sum_loss=sum_loss,
                       arm=arm,data=cfg["data"],registration=cfg["registration"]),tmp)
            tmp.replace(state)
    net.eval()
    weights=folder/"weights.pt"
    if not weights.exists():
        course.trainer.freeze(net,weights)
    fixed=torch.load(weights,map_location="cuda",weights_only=True)["state"]
    assert all(torch.equal(value,fixed[k]) for k,value in net.state_dict().items())
    with torch.inference_mode():
        point=measure.measure(net,weights,folder)
    point.update(config=cfg,mean_loss=sum_loss/step,probe=probes(folder,weights,held))
    course.register(folder/"summary.json",point)
    measure.event(folder,"rollout-donor-measured",dict(dev=point["dev"],stage=point["stage"],held_native=point["probe"]["native"]["wins"],
                  updates=step,weights=point["weights"]))
    if point["dev"]>=25:
        torch.set_num_threads(1)
        with torch.inference_mode():
            replay(folder)
    return point


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"elite-initialization/complete.json").exists() and torch.cuda.is_available()
    register()
    assert digest(OUT/"train.npz")==read(OUT/"data.json")["data"]
    with np.load(OUT/"train.npz",allow_pickle=False) as packed:
        data={k:packed[k] for k in packed.files}
    eligible=checks(data)
    held=read(FOLDER/"probe.json")
    points=[]
    for budget in STEPS:
        for arm in ARMS:
            p=prepare(arm,budget,data,eligible,held)
            points.append(dict(arm=arm,updates=budget,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                               **{b:p["probe"][b]["wins"] for b in ("native","d32","d16")}))
    del data
    nominees={}
    for arm in ARMS:
        winner=max((p for p in points if p["arm"]==arm),key=lambda p:(p["dev"]>=50,p["native"],p["d32"],p["d16"],-p["updates"]))
        if winner["native"]>=5 or winner["dev"]>=25:
            nominees["rollout-"+arm]=winner
    course.register(OUT/"nominations.json",dict(candidates=points,nominees=nominees))
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    selection=BANK/"decisions/uniform-diagnostic.json"
    old_init=measure.initialize
    def initialize(origin,seed):
        learner=old_init("grpo",seed)
        assert not learner.optim.state
        p=nominees[origin]
        weights=OUT/"models"/p["arm"]/str(p["updates"])/"weights.pt"
        assert digest(weights)==p["weights"]
        learner.net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
        for group in learner.optim.param_groups:
            group["lr"]=.000025
        return learner
    outcomes=[]
    for budget in ONLINE:
        for origin,p in nominees.items():
            cfg=dict(method="grpo",group=4,origin=origin,course="native-rollout-transfer",seed=SEED,budget=budget,
                     starts_per_batch=WIDTH,learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),
                     selection_file=selection.name,selection_sha=digest(selection),source_weights=p["weights"])
            with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
                result=night.run(cfg,bank,rows,RetrySchedule)
            assert read(HERE/"baselines"/f"{origin}-{SEED}"/"dev/rides.json")==read(OUT/"models"/p["arm"]/str(p["updates"])/"dev/rides.json")
            if result["dev"]>=50:
                night.verify_candidate(cfg,result)
                publish()
                return
            outcomes.append(dict(origin=origin,budget=budget,dev=result["dev"],stage=result["stage"],commands=result["commands"],
                                 updates=result["updates"],weights=result["weights"]))
            publish()
    course.register(OUT/"complete.json",dict(nominations=digest(OUT/"nominations.json"),outcomes=outcomes))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
