"""Проверка суммы градиентов, нулевой контрольной ветви и восстановления выборки."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from online_positive_replay import ARMS, OUT, SharedSchedule, add_replay, fitter, positive, register
from achieved_inventory import OUT as GOALS
from frontier_data import FOLDER
import pooled_groups
from protocol import HERE, SEED, course, digest, read


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=torch.nn.Linear(3,8)

    def forward(self,grid,geo,local):
        return self.layer(local)


def main():
    torch.manual_seed(1303)
    spec=register()
    rng=np.random.default_rng(42)
    families=[[0,1],[2,3]]
    first=np.array([0,2,4,6,8])
    bounds=np.arange(65)*3
    table=dict(grids=np.zeros((192,2,2),np.uint8),geometry=np.zeros((192,6),np.int16),
               local=rng.standard_normal((192,3)).astype(np.float32),action=rng.integers(8,size=192),
               reward=rng.uniform(.85,1.,size=192).astype(np.float32))
    learner=SimpleNamespace(net=Toy(),updates=17)
    state=torch.random.get_rng_state().clone()
    max_error=0.
    for label,lam in ARMS.items():
        if lam==0:
            assert fitter(table,families,(first,bounds),dict(replay_coefficient=0.)) is pooled_groups.fit_pooled
            continue
        learner.net.zero_grad(set_to_none=True)
        p=tuple(learner.net.parameters())
        ordinary=sum(v.square().sum() for v in p)*.032
        ordinary.backward()
        rng_key=np.random.default_rng([SEED,17,103])
        ids=positive.sample(rng_key,families,(first,bounds),True)[:48]
        inputs=torch.from_numpy(table["local"][ids])
        logits=learner.net.layer(inputs)/.25
        actions=torch.from_numpy(table["action"][ids])
        rewards=torch.from_numpy(table["reward"][ids])
        old=-(logits.log_softmax(1)[torch.arange(48),actions]*rewards).mean()
        exact=torch.autograd.grad(sum(v.square().sum() for v in p)*.032+lam*old,p)
        value=add_replay(learner,table,families,(first,bounds),SEED,lam)
        assert abs(value-float(old.detach()))<1e-6
        errors=[float((v.grad-g).abs().max()) for v,g in zip(p,exact,strict=True)]
        max_error=max(max_error,*errors)
        assert max(errors)<2e-6 and learner.updates==17 and torch.equal(state,torch.random.get_rng_state())
        learner.net.zero_grad(set_to_none=True)
        assert value==add_replay(learner,table,families,(first,bounds),SEED,lam)
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    bank.update({"goal-"+k:v for k,v in read(GOALS/"train.json").items()})
    schedules=[SharedSchedule(bank,SEED) for _ in ARMS]
    for (name,_),s in zip(ARMS.items(),schedules,strict=True):
        s.begin_block(dict(course=name))
    for j in range(600):
        trip=[s.next() for s in schedules]
        assert len(set(trip))==1
        if j%3==0:
            for s in schedules: s.weak.add(trip[0][0])
    result=dict(driver=spec["driver"],check=digest(Path(__file__)),max_combined_gradient_error=max_error,
                pure_control_is_original=True,same_initial_schedules=600,replay_rng="deterministic by completed optimizer step; torch RNG unchanged",
                data=digest(positive.OUT/"check.json"))
    course.register(OUT/"check.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
