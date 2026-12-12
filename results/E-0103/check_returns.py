"""Независимо проверить наблюдения и цели возвратов в каждой части учебного архива."""
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from achieved_inventory import OUT as MAPS, SOURCE
from achieved_returns import OUT, SAMPLES
from frontier_data import FOLDER, shape
from policy_impl import batch, encode
from protocol import HERE, course, digest, read
from return_pretraining import GAMMA, returns


def main():
    data=read(OUT/"data.json")
    parents=read(OUT/"data-registration.json")["parents"]
    bank={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    bank.update({r["task_id"]:r for pool in read(MAPS/"train.json").values() for r in pool})
    held={r["geometry"] for pool in read(FOLDER/"probe.json").values() for r in pool}
    held.update(shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev"))
    assert all(r["geometry"] not in held and "train" in r["name"] for r in bank.values())
    first={}
    with (HERE/"runs"/SOURCE/"groups.jsonl").open(encoding="utf-8") as file:
        for line in file:
            g=json.loads(line)
            if g["task"] in bank and g["task"] not in first:
                first[g["task"]]=g
    counts=Counter()
    rng=random.Random(103219)
    for i,shard in enumerate(data["shards"]):
        prefix=OUT/"shards"/f"{i:02}"
        assert digest(prefix.with_suffix(".json"))==shard["manifest"] and digest(prefix.with_suffix(".npz"))==shard["data"]
        log=read(prefix.with_suffix(".json"))
        with np.load(prefix.with_suffix(".npz"),allow_pickle=False) as arrays:
            idx=0
            test_bits=set(rng.sample(range(len(log["rides"])),min(12,len(log["rides"]))))
            for ordinal,(tid,parent,group,j,n,status,reward) in enumerate(log["rides"]):
                length=min(SAMPLES,n)
                sl=slice(idx,idx+length)
                assert np.all(arrays["parent"][sl]==parents.index(parent))
                assert np.all(arrays["augmented"][sl]==int(tid!=parent)) and np.allclose(arrays["reward"][sl],reward)
                remaining=arrays["remaining"][sl]
                assert remaining[0]==n-1 and remaining[-1]==0 and all(a>b for a,b in zip(remaining,remaining[1:]))
                assert np.all(arrays["action"][sl]<8)
                if ordinal in test_bits:
                    old=first[parent]
                    assert old["group"]==group
                    actions=old["rides"][j]["commands"]
                    ride=course.CourseRide(bank[tid])
                    chosen={int(n-1-d):k for k,d in enumerate(remaining)}
                    for t in range(n):
                        if t in chosen:
                            ix=idx+chosen[t]
                            tensors=batch([encode(ride.view())],"cpu")
                            for name,value in zip(("grids","geometry","local"),tensors,strict=True):
                                assert np.array_equal(arrays[name][ix],value[0].numpy())
                            assert arrays["action"][ix]==int(actions[t])
                            counts["observations"]+=1
                        assert ride.step(int(actions[t]))[1]==(t==n-1)
                    result=ride.record()
                    assert result["status"]==status and result["steps"]==n and abs(result["actual_return"]-reward)<1e-10
                    backed=0.
                    expected=[]
                    for time in reversed(range(n)):
                        backed=(reward if time==n-1 else 0.)+GAMMA*backed
                        if time in chosen:
                            expected.append(backed)
                    assert np.allclose(returns(arrays["reward"][sl],remaining),expected[::-1],atol=1e-7)
                    counts["replays"]+=1
                    counts["commands"]+=n
                idx+=length
            assert idx==len(arrays["action"])==shard["states"]
    course.register(OUT/"check.json",dict(driver=digest(HERE/"return_pretraining.py"),check=digest(Path(__file__)),
        data=digest(OUT/"data.json"),**counts,split="All source geometries released train, disjoint from E-0095, E-0018 dev and 40 held training-bank geometries.",
        q_target="Compared gamma^remaining times true terminal reward to reverse recurrence G_t=r_t+gamma G_(t+1) for every retained action of sampled rides."))
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
