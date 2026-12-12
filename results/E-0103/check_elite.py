"""Сверить выборку команд и численную производную подготовки весов по собственным финишам."""
from pathlib import Path
import random

import numpy as np
import torch

from elite_initializer import BATCH, OUT, draw, load, objective, register
from frontier_data import FOLDER
from native_success_inventory import OUT as ARCHIVE
from policy_impl import encode
from protocol import SEED, course, digest, read
from rotation_probe import action_map, transformed


def main():
    spec=register()
    data,families,bounds=load()
    ids=read(OUT/"data-registration.json")["parents"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    best=read(ARCHIVE/"success-inventory.json")["best"]
    pairs=random.Random(103262).sample(range(len(ids)*8),192)
    states=0
    for pair in pairs:
        parent,ori=divmod(pair,8)
        tid=ids[parent]
        mirror,turns=divmod(ori,4)
        row=transformed(tasks[tid],turns,bool(mirror))
        env=course.CourseRide(row)
        moves=action_map(turns,bool(mirror))
        for i,k in enumerate(range(bounds[pair],bounds[pair+1])):
            a=moves[int(best[tid]["commands"][i])]
            layout,geo,local=encode(env.view())
            h,w=layout.shape
            grid=data["grids"][k]
            assert np.array_equal(grid[:h,:w],layout) and not grid[h:].any() and not grid[:h,w:].any()
            assert np.array_equal(data["geometry"][k],geo) and np.array_equal(data["local"][k],local)
            assert (data["action"][k],data["orientation"][k],data["parent"][k])==(a,ori,parent)
            assert abs(float(data["reward"][k])-best[tid]["actual_return"])<1e-6
            assert env.step(a)[1]==(k+1==bounds[pair+1])
            states+=1
        assert env.record()["status"]=="SUCCESS"
    rng=np.random.default_rng(SEED)
    samples=[]
    for i in range(500):
        state=rng.bit_generator.state
        sample=draw(rng,families,bounds)
        replica=np.random.default_rng()
        replica.bit_generator.state=state
        assert np.array_equal(sample,draw(replica,families,bounds))
        samples.append(sample)
    sampled=data["parent"][np.concatenate(samples)]
    counts=np.bincount(sampled,minlength=len(ids))
    family_counts=[int(counts[v].sum()) for v in families]
    assert counts.min()>0 and max(family_counts)-min(family_counts)<.015*len(sampled)
    q=torch.tensor([[.2,-.4,.8,1.,-.3,0.,.4,-1.],[.1,1.3,-1.,-.1,-.4,.3,1.,0.]],dtype=torch.float64,requires_grad=True)
    a=torch.tensor([5,2])
    G=q.new_tensor([.85,1.])
    loss=objective(q,a,G)
    actual=torch.autograd.grad(loss,q)[0]
    expected=(q.detach().div(.25).softmax(1)-torch.nn.functional.one_hot(a,8))*G[:,None]/(.25*len(a))
    torch.testing.assert_close(actual,expected)
    report=dict(driver=spec["driver"],script=digest(Path(__file__)),registration=digest(OUT/"registration.json"),
                verified_native_rides=len(pairs),verified_encoded_states=states,sampler_draws=500*BATCH,
                family_counts=family_counts,min_draws_per_map=int(counts.min()),max_gradient_error=float((actual-expected).abs().max()))
    course.register(OUT/"check.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
