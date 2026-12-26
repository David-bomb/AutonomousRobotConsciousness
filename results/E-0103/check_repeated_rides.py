"""Проверить одинаковые выборки карт, альтернативные траектории и декодирование наблюдения."""
from pathlib import Path
import random

import numpy as np

from frontier_data import FOLDER
from policy_impl import encode
from protocol import SEED, course, digest, read
from repeated_ride_training import OUT, load, register, sample
from rotation_probe import action_map, transformed


def main():
    reg=register()
    data=read(OUT/"data.json")
    arrays,families,lookup=load()
    first,bounds=lookup
    ids=sorted(data["selected"])
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    counts=data["counts"]
    assert len(set(ids))==counts["parents"]==500 and all(1<=n<=4 for n in np.diff(first))
    for tid in ids:
        routes=data["selected"][tid]
        assert len(routes)==len(set(routes)) and len(routes[0])==min(map(len,routes))
    # Decode the flattened index without using the sampler's forward mapping.
    def decode(indices):
        bands=np.searchsorted(bounds[1:],indices,side="right")
        route,ori=np.divmod(bands,8)
        parent=np.searchsorted(first[1:],route,side="right")
        return parent,route-first[parent],ori
    rng0,rng1=np.random.default_rng(SEED),np.random.default_rng(SEED)
    alternatives=0
    seen=set()
    for _ in range(500):
        a=decode(sample(rng0,families,lookup,False))
        b=decode(sample(rng1,families,lookup,True))
        assert np.array_equal(a[0],b[0]) and np.array_equal(a[2],b[2]) and (a[1]==0).all()
        alternatives+=int((b[1]>0).sum())
        seen.update(b[0].tolist())
    assert alternatives>0 and len(seen)==500 and rng0.bit_generator.state==rng1.bit_generator.state
    steps=0
    trials=random.Random("E103-repeat-check").sample(range((len(bounds)-1)),160)
    for code in trials:
        route,ori=divmod(code,8)
        parent=int(np.searchsorted(first[1:],route,side="right"))
        tid=ids[parent]
        native=data["selected"][tid][route-first[parent]]
        mirror,turns=divmod(ori,4)
        env=course.CourseRide(transformed(rows[tid],turns,bool(mirror)))
        mapping=action_map(turns,bool(mirror))
        idx=np.arange(bounds[code],bounds[code+1])
        canvases=arrays["grids"][idx]
        assert len(idx)==len(native)
        for j,s in enumerate(idx):
            cells,geo,local=encode(env.view())
            canvas=canvases[j]
            h,w=cells.shape
            assert np.array_equal(cells,canvas[:h,:w]) and not canvas[h:].any() and not canvas[:h,w:].any()
            assert np.array_equal(geo,arrays["geometry"][s]) and np.array_equal(local,arrays["local"][s])
            action=mapping[int(native[j])]
            if action!=arrays["action"][s] or env.step(action)[1]!=(j+1==len(idx)):
                raise ValueError("Unexpected recorded action or episode length")
        r=env.record()
        assert r["success"] and np.allclose(arrays["reward"][idx],r["actual_return"],rtol=0,atol=1e-7)
        steps+=len(idx)
    receipt=dict(script=digest(Path(__file__)),driver=reg["driver"],data=digest(OUT/"data.json"),
                 maps=counts["parents"],paired_examples=48000,alternative_draws=alternatives,
                 identical_parent_orientation=True,checked_native_transforms=len(trials),checked_observations=steps)
    course.register(OUT/"check-v2.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    main()
