"""Проверки E94 до допуска обучения. Только синтетика и train."""
from dataclasses import replace
import random

import numpy as np
import torch

from episodes import HERE, REWARDS, BlindView, Environment, Level, MOVES, Ride, Status
from episodes import digest, load_rows, penalty, write_json
from policy_impl import Navigator, batch, encode


def main():
    out = HERE/"runs/C94-CHECK-R1"
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(9402)
    torch.set_num_threads(1)
    rng = random.Random(9402)
    commands = 0
    net = Navigator().eval()
    for row in load_rows("train")[:12]:
        ride = Ride(row,"base")
        level = Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
        reference = Environment(level)
        while reference.status == Status.RUNNING:
            obs = ride.env.view
            altered = replace(obs,fuel=(obs.fuel+37)%101,health=(obs.health+53)%101)
            state = encode(ride.view())
            other = encode(BlindView.observe(altered))
            assert all(np.array_equal(a,b) for a,b in zip(state,other))
            if reference.steps == 0:
                with torch.inference_mode():
                    first = net(*batch([state],"cpu"))
                    changed = net(*batch([other],"cpu"))
                    together = net(*batch([state,other],"cpu"))
                    assert torch.equal(first,changed)
                    assert torch.allclose(together,first.expand_as(together),atol=1e-6,rtol=1e-5)
                    assert (together.argmax(1) == first.argmax(1)).all()
            action = rng.randrange(8)
            reference.step(MOVES[action])
            ride.step(action)
            assert ride.env.view == reference.view
            assert ride.env.status == reference.status and ride.env.limit == 8*ride.w*ride.h
            commands += 1
        ride.record()

    with torch.inference_mode():
        for h,w in ((56,57),(57,56),(11,50),(56,10),(64,64)):
            view = replace(ride.view(),memory=tuple("?"*w for _ in range(h)),position=(0,0),
                           dx=w-1,dy=h-1)
            grids,geom,local = batch([encode(view)],"cpu")
            for encoder in ("cnn","pool"):
                model = Navigator(encoder).eval()
                before = model(grids,geom,local)
                dirty = grids.clone()
                dirty[:,h:,:] = 4
                dirty[:,:,w:] = 7
                assert torch.equal(before,model(dirty,geom,local))
                assert before.shape == (1,8)
    devs = []
    for version in REWARDS:
        for s in (21,50,82,113):
            values = np.array([penalty(i,s,version) for i in range(32*s)])
            assert values[0] == 0 and values[-1] == .15 and (np.diff(values)>=0).all()
            assert (1-values > 0).all()
            for end in (s,3*s,4*s,10*s,30*s):
                for finish in (0,1):
                    delta = -np.diff(values[:end+1])
                    delta[-1] += finish
                    devs.append(abs(delta.sum()-(finish-values[end])))
    assert max(devs)<1e-10
    assert np.allclose([penalty(t,50,"base") for t in (50,150,250)],[.01,.02,.035])
    result = dict(seed=9402,native_commands=commands,matched=True,withheld_stock_invariant=True,
                  mask_shapes=5,encoders=2,reward_versions=list(REWARDS),
                  reward_max_error=max(devs),policy_sha=digest(HERE/"policy_impl.py"),
                  environment_sha=digest(HERE.parents[1]/"maze/environment.py"))
    write_json(out/"result.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    main()

