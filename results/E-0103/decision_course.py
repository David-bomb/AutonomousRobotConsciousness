"""GRPO для одного решения при общей наблюдаемой предыстории и полных настоящих продолжениях."""
from dataclasses import dataclass
import random
from unittest.mock import patch

import numpy as np
import torch

from action_returns import OUT, cases
from achieved_inventory import OUT as MAPS
from family_report import publish
from frontier_data import FOLDER
import night
from objectives import update
from policy_impl import batch, encode
from protocol import HERE, SEED, Schedule, course, digest, read

VARIANTS=("decision-sampled","decision-eight")
BUDGETS=(131072,262144,524288)
WIDTH=8


class DecisionSchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        index=read(OUT/"training-cases.json")["cases"]
        kinds={}
        for r in index:
            kinds.setdefault((r["kind"],r["family"]),[]).append(r["id"])
        self.strata=kinds
        self.shuffle=random.Random(f"E103-decision-order/{seed}")
        self.stratum_deck=[]
        self.task_decks={}

    def next(self):
        slot=self.i%10
        self.i+=1
        if slot==9 and self.weak:
            task=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(task)
            return task,"retry"
        if not self.stratum_deck:
            self.stratum_deck=self.shuffle.sample(sorted(self.strata),len(self.strata))
        k=self.stratum_deck.pop()
        if not self.task_decks.get(k):
            self.task_decks[k]=self.shuffle.sample(self.strata[k],len(self.strata[k]))
        return self.task_decks[k].pop(),k[0]


@dataclass
class DecisionRide:
    observation:tuple
    old:tuple
    action:int
    reward:float
    commands:int
    enumerated:bool

    def __len__(self):
        return self.commands


def choose(cdf,u):
    return next((k for k,p in enumerate(cdf[:-1]) if u<p),7)


@torch.no_grad()
def panel(net,row,case,seed,enumerated,device):
    envs=[course.CourseRide(row) for _ in range(32)]
    for env in envs:
        for a in case["prefix"]:
            assert not env.step(int(a))[1]
    root=envs[0].view()
    state=encode(root)
    old=tuple((net(*batch([state],device))/.25).log_softmax(1)[0].tolist())
    cdf=np.exp(np.array(old)).cumsum().tolist()
    rng=random.Random(f"{seed}/first")
    actions=[i%8 if enumerated else choose(cdf,rng.random()) for i in range(32)]
    active=[i for i,env in enumerate(envs) if not env.step(actions[i])[1]]
    caches={root:cdf}
    generators=[random.Random(f"{seed}/{case['id']}/{j}") for j in range(4)]
    while active:
        views=[envs[i].view() for i in active]
        fresh=list(dict.fromkeys(v for v in views if v not in caches))
        if fresh:
            probs=(net(*batch([encode(v) for v in fresh],device))/.25).softmax(1)
            caches.update(zip(fresh,probs.double().cumsum(1).tolist(),strict=True))
        uniforms=[r.random() for r in generators]
        active=[i for i,v in zip(active,views,strict=True) if not envs[i].step(choose(caches[v],uniforms[i//8]))[1]]
    records=[env.record() for env in envs]
    d=len(case["prefix"])
    assert all(r["commands"][:d]==case["prefix"] and int(r["commands"][d])==a for r,a in zip(records,actions,strict=True))
    learned=[DecisionRide(state,old,a,r["actual_return"],r["steps"],enumerated) for r,a in zip(records,actions,strict=True)]
    return learned,records


def decision_loss(logp,old,actions,rewards,enumerated):
    old_pick=old.gather(1,actions)
    w=8*old_pick.exp() if enumerated else torch.ones_like(rewards)
    w=w/w.sum(1,keepdim=True)
    shifted=rewards-rewards[:,:1]
    centered=shifted-(w*shifted).sum(1,keepdim=True)
    sd=(w*centered.square()).sum(1,keepdim=True).sqrt()
    advantage=centered/(sd+1e-4)
    ratio=(logp.gather(1,actions)-old_pick).exp()
    minimum=torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage)
    return -(w*minimum).sum(1).mean(),(w*((ratio<.8)|(ratio>1.2)).to(w.dtype)).sum(1).mean().detach()


def fit(learner,paths,ignored,method):
    assert method=="grpo" and len(paths)%32==0
    sets=[paths[i:i+32] for i in range(0,len(paths),32)]
    stats=[]
    for _ in range(4):
        learner.rng.shuffle(sets)
        for pos in range(0,len(sets),4):
            part=sets[pos:pos+4]
            state=[s[0].observation for s in part]
            logp=(learner.net(*batch(state,"cuda"))/.25).log_softmax(1)
            old=logp.new_tensor([s[0].old for s in part])
            actions=torch.tensor([[r.action for r in s] for s in part],device=logp.device)
            rewards=logp.new_tensor([[r.reward for r in s] for s in part])
            loss,clip=decision_loss(logp,old,actions,rewards,part[0][0].enumerated)
            learner.optim.zero_grad(set_to_none=True)
            loss.backward()
            stats.append((float(loss.detach()),float(clip),update(learner)))
    return stats


def register():
    sample=cases(18)
    index=[c for r,c in sample]
    assert len({c["id"] for c in index})==len(index)
    course.register(OUT/"training-cases.json",dict(cases=index,original=digest(FOLDER/"train.json"),achieved=digest(MAPS/"train.json"),
                    generator=digest(HERE/"action_returns.py")))
    reg=dict(seed=SEED,origin="E-0102 GRPO",variants=VARIANTS,group=32,states_per_collection=WIDTH,
         budget_commands=BUDGETS,epochs=4,states_per_optimizer_step=4,lr=.0001,T=.25,device="cuda",
         objective="One-decision clipped GRPO; full physical terminal rewards; intact native prefix, one selected command, stochastic suffix. Center and scale per state. For four forced draws of every first action weight by its old policy probability divided by 1/8; sampled-action control has unit weights.",
         gate="If either arm exceeds 25, repeat both to its best budget on seed+1.",
         index=digest(OUT/"training-cases.json"),pilot=digest(OUT/"probe-result.json"),check=digest(OUT/"check-v2.json"),
         code={f:digest(HERE/f) for f in ("decision_course.py","night.py","objectives.py","measure.py")})
    assert read(OUT/"check-v2.json")["driver"]==reg["code"]["decision_course.py"]
    course.register(OUT/"training-registration.json",reg)
    return sample,reg


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"pooled-transfer/complete.json").exists() and read(OUT/"probe-result.json")["gate"]
    sample,reg=register()
    bank=read(HERE/"train-pools.json")
    rows={c["id"]:r for r,c in sample}
    index={c["id"]:c for r,c in sample}
    findings=[]
    def pair(seed,budget):
        for variant in VARIANTS:
            def collect(learner,row,group):
                assert group==32
                return panel(learner.net,row,index[row["task_id"]],learner.rng.getrandbits(52),variant=="decision-eight","cuda")
            cfg=dict(method="grpo",group=32,origin="grpo",seed=seed,course=variant,budget=budget,starts_per_batch=WIDTH,
                     family_bank=digest(FOLDER/"train.json"),achieved_bank=digest(MAPS/"train.json"),selection=reg["index"])
            with patch.object(night,"collect",collect),patch.object(night,"fit",fit):
                point=night.run(cfg,bank,rows,DecisionSchedule)
            if point["dev"]>=50:
                night.verify_candidate(cfg,point)
                publish()
                return
            publish()
            findings.append(dict(variant=variant,seed=seed,budget=budget,dev=point["dev"],stage=point["stage"],commands=point["commands"],
                                 groups=point["groups"],updates=point["updates"],weights=point["weights"]))
    for b in BUDGETS:
        pair(SEED,b)
        if (HERE/"verified-target.json").exists():
            return
    best=max(findings,key=lambda r:(r["dev"],r["stage"],-r["budget"]))
    if best["dev"]>25:
        for b in BUDGETS:
            pair(SEED+1,b)
            if (HERE/"verified-target.json").exists():
                return
            if b==best["budget"]:
                break
    course.register(OUT/"complete.json",dict(points=findings))


if __name__=="__main__":
    from decision_course import main as execute_main
    execute_main()
