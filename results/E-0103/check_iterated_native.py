"""Проверить вложенные наборы и попарно совпадающий такт прямой и обратной поездок."""
from pathlib import Path
import random

import numpy as np

from frontier_data import FOLDER
from iterated_native import OUT, load, register, sample
from protocol import SEED, course, digest, read
from reverse_own_traces import reversed_row
from rotation_probe import transformed
from policy_impl import encode


def main():
    spec=register()
    data,arms,bounds,index,ids=load()
    plan=read(OUT/"banks.json")
    assert ids==plan["old"]+plan["added"] and len(set(ids))==len(ids)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    def decode(v):
        codes=np.searchsorted(bounds[1:],v,side="right")
        route,ori=np.divmod(codes,8)
        return route,ori,v-bounds[codes]
    routes={i:(t,"native") for i,t in enumerate(ids)}
    for kind in ("paired-forward","paired-reverse"):
        routes.update({j:(t,kind) for t,j in index.get(kind,{}).items()})
    checked=0
    drawn={}
    alterations=0
    for arm,opts in arms.items():
        rng=np.random.default_rng(SEED)
        seen=set()
        for _ in range(500):
            root,ori,t=decode(sample(rng,opts,bounds))
            seen.update(routes[i][0] for i in root)
        expected=plan["old"] if arm=="base" else ids
        assert seen==set(expected)
        drawn[arm]=len(seen)
    if "paired-forward" in arms:
        rng0,rng1=np.random.default_rng(SEED),np.random.default_rng(SEED)
        for _ in range(250):
            x,a,k=decode(sample(rng0,arms["paired-forward"],bounds))
            y,b,j=decode(sample(rng1,arms["paired-reverse"],bounds))
            assert np.array_equal(a,b) and np.array_equal(k,j)
            for u,v in zip(x,y,strict=True):
                assert routes[u][0]==routes[v][0]
                if u!=v:
                    assert (routes[u][1],routes[v][1])==("paired-forward","paired-reverse")
                    alterations+=1
        assert alterations>0
    variants=[8*r+ori for r in routes for ori in range(8) if r>=len(plan["old"])]
    for code in random.Random(103356).sample(variants,min(200,len(variants))):
        route,ori=divmod(code,8)
        tid,kind=routes[route]
        row=tasks[tid] if kind!="paired-reverse" else reversed_row(tasks[tid])
        m,t=divmod(ori,4)
        env=course.CourseRide(transformed(row,t,bool(m)))
        where=np.arange(bounds[code],bounds[code+1])
        grid=data["grids"][where]
        geom=data["geometry"][where]
        local=data["local"][where]
        actions=data["action"][where]
        for j,a in enumerate(actions):
            cells,geo,vec=encode(env.view())
            h,w=cells.shape
            assert np.array_equal(cells,grid[j,:h,:w]) and not grid[j,h:].any() and not grid[j,:h,w:].any()
            assert np.array_equal(geo,geom[j]) and np.array_equal(vec,local[j])
            if env.step(int(a))[1]!=(j+1==len(where)):
                raise ValueError("Unexpected episode length")
        record=env.record()
        assert record["success"] and np.allclose(data["reward"][where],record["actual_return"],rtol=0,atol=1e-7)
        checked+=len(where)
    receipt=dict(script=digest(Path(__file__)),driver=spec["driver"],data=digest(OUT/"data.json"),
                 drawn_maps=drawn,matched_direction_substitutions=alterations,physical_cases=min(200,len(variants)),
                 checked_states=checked)
    course.register(OUT/"check-v2.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    main()
