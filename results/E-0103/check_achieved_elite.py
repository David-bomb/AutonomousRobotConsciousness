"""Проверка общей последовательности мини-батчей и кодирования достигнутых целей."""
from pathlib import Path
import random

import numpy as np

from achieved_elite import Column, OUT, base_draw, datasets, draw_mixed, register
from achieved_elite_data import MAPS
from policy_impl import encode
from protocol import SEED, course, digest, read
from rotation_probe import transformed


def main():
    reg=register()
    native,families,bounds,extra,nested,offsets=datasets()
    n=len(native["grids"])
    a,b=np.random.default_rng(SEED),np.random.default_rng(SEED)
    chosen=[]
    for i in range(500):
        x=base_draw(a,families,bounds)
        y=draw_mixed(b,families,bounds,n,nested,offsets)
        assert np.array_equal(x[:48],y[:48]) and a.bit_generator.state==b.bit_generator.state
        assert (y[48:]>=n).all() and (y[48:]<n+len(extra["task"])).all()
        chosen.extend(y[48:]-n)
    assert len(set(extra["task"][chosen].tolist()))>1500
    ids=read(OUT/"data-registration.json")["tasks"]
    tasks={r["task_id"]:r for pool in read(MAPS/"train.json").values() for r in pool}
    grid=Column(native["grids"],extra["packed_grid"],True)
    states=0
    for pair in random.Random(103272).sample(range(len(ids)*8),160):
        task,ori=divmod(pair,8)
        mirror,turns=divmod(ori,4)
        env=course.CourseRide(transformed(tasks[ids[task]],turns,bool(mirror)))
        for i in range(offsets[pair],offsets[pair+1]):
            cells,geo,loc=encode(env.view())
            h,w=cells.shape
            physical=grid[np.array([0,n+i])]
            assert np.array_equal(physical[0],native["grids"][0])
            assert np.array_equal(physical[1,:h,:w],cells) and not physical[1,h:].any() and not physical[1,:h,w:].any()
            assert np.array_equal(extra["geometry"][i],geo) and np.array_equal(extra["local"][i],loc)
            assert env.step(int(extra["action"][i]))[1]==(i+1==offsets[pair+1])
            states+=1
        assert env.record()["status"]=="SUCCESS" and abs(env.record()["actual_return"]-extra["reward"][i])<1e-6
    result=dict(driver=reg["driver"],script=digest(Path(__file__)),data=digest(OUT/"data.json"),native_indices_matched=500*48,
                full_rng_states_matched=500,extra_tasks_drawn=len(set(extra["task"][chosen].tolist())),
                independent_native_rides=160,verified_root_and_step_tensors=states)
    course.register(OUT/"check.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
