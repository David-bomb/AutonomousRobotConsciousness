"""Проверить вложенность выборок и физически воспроизвести новые данные для 500/573 карт."""
from collections import Counter
from pathlib import Path
import random

import numpy as np

from expanded_elite import OUT, load, original
from expanded_elite_data import EXPLORATION
from frontier_data import FOLDER
from policy_impl import encode
from protocol import SEED, course, digest, read
from rotation_probe import transformed


def main():
    arrays,bounds,families,banks=load()
    ids=banks["old"]+banks["added"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    extra=read(EXPLORATION/"expansion-result.json")["new_native_wins"]
    assert set(extra)==set(banks["added"]) and set(banks["old"]).isdisjoint(extra)
    stats={}
    previous=set(banks["old"])
    for size in banks["sizes"]:
        pool=set(ids[:size])
        assert previous<=pool and len(pool)==size
        previous=pool
        rng=np.random.default_rng(SEED)
        sampled=np.concatenate([original.draw(rng,families(size),bounds[:size*8+1]) for _ in range(500)])
        drawn=set(arrays["parent"][sampled].tolist())
        assert drawn==set(range(size))
        stats[str(size)]=dict(states=int(bounds[8*size]),distinct_drawn=len(drawn),
                added_families=Counter(tasks[t]["family"] for t in ids[428:size]))
    states=0
    for k in random.Random(103267).sample(range(428*8,len(ids)*8),160):
        i,ori=divmod(k,8)
        mirror,turns=divmod(ori,4)
        source=tasks[ids[i]]
        env=course.CourseRide(transformed(source,turns,bool(mirror)))
        for s in range(bounds[k],bounds[k+1]):
            cells,geo,local=encode(env.view())
            h,w=cells.shape
            canvas=arrays["grids"][s]
            assert np.array_equal(cells,canvas[:h,:w]) and not canvas[h:].any() and not canvas[:h,w:].any()
            assert np.array_equal(geo,arrays["geometry"][s]) and np.array_equal(local,arrays["local"][s])
            assert (arrays["parent"][s],arrays["orientation"][s])==(i,ori)
            assert env.step(int(arrays["action"][s]))[1]==(s+1==bounds[k+1])
            states+=1
        rec=env.record()
        assert rec["status"]=="SUCCESS" and abs(arrays["reward"][s]-rec["actual_return"])<1e-6 and rec["actual_return"]==extra[ids[i]]["native"]["actual_return"]
    result=dict(banks=digest(OUT/"banks.json"),data=digest(OUT/"data.json"),by_size=stats,independent_rides=160,
                verified_observations=states,script=digest(Path(__file__)))
    course.register(OUT/"check.json",result)
    print("Validated expanded sets",stats,"states",states,flush=True)


if __name__=="__main__":
    main()
