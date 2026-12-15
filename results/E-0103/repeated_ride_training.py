"""Сравнить влияние разных успешных поездок одного агента на одних и тех же картах."""
from pathlib import Path
from review_revision import revised
from transfer_nominees import transfer_nominees
from unittest.mock import patch

import numpy as np
import torch

import elite_initializer as original
from frontier_data import FOLDER
from protocol import HERE, SEED, course, digest, read
from repeated_ride_data import ACTOR, OUT, SOURCE

ARMS=("single","multiple")
ONLINE=(4096,16384,65536,131072)


def register():
    spec=dict(driver=digest(Path(__file__)),preparer=digest(HERE/"elite_initializer.py"),
              data_plan=digest(OUT/"data-registration.json"),native=digest(FOLDER/"train.json"),
              parent=digest(ACTOR/"weights.pt"),seed=SEED,device="cuda",arms=ARMS,steps=original.STEPS,
              batch=original.BATCH,lr=.0001,T=.25,
              sample="Start both branches from the true native online 28 with fresh Adam. Identical uniformly drawn family, parent, orientation and relative time per example, equal update counts. One arm always learns from the shortest observed native success; the other samples a uniformly random trajectory among the registered actual successes on that same parent. The physical terminal reward weights each action. No diversity term in the loss.",
              transfer="Rank each preparation arm on held native40, d32, d16, lower update count. Both nominees get fresh online GRPO with four trajectories per start and sixteen starts per optimizer batch, lr=.000025, on the same retry-uniform course as the earlier 28. Only an independently reproduced >=50/100 online native dev score meets the goal.",
              online=ONLINE)
    return revised(OUT/"training-registration.json",OUT/"training-registration-v2.json",spec,"driver")


class PackedGrids:
    def __init__(self,packed):
        self.packed=packed

    def __getitem__(self,indices):
        x=self.packed[indices]
        result=np.empty((*x.shape[:2],x.shape[2]*2),np.uint8)
        result[:,:,::2]=x&15
        result[:,:,1::2]=x>>4
        return result


def load():
    data=read(OUT/"data.json")
    total=data["counts"]["states"]
    arrays={}
    keys=[]
    counts=[]
    lengths=[]
    start=0
    for i,chunk in enumerate(data["shards"]):
        path=OUT/"shards"/f"{i:03d}.npz"
        assert digest(path)==chunk["sha"]
        end=start+chunk["states"]
        with np.load(path,allow_pickle=False) as shard:
            for name in shard.files:
                a=shard[name]
                if name not in arrays:
                    arrays[name]=np.empty((total,*a.shape[1:]),dtype=a.dtype)
                arrays[name][start:end]=a
        keys.extend(chunk["ids"])
        counts.extend(chunk["per_parent"])
        lengths.extend(chunk["lengths"])
        start=end
    assert start==total==8*sum(lengths) and keys==sorted(data["selected"])
    arrays["grids"]=PackedGrids(arrays.pop("packed_grid"))
    families={}
    tags=read(SOURCE/"calibration-result.json")["labels"]
    for i,tid in enumerate(keys):
        families.setdefault(tags[tid]["family"],[]).append(i)
    first=np.r_[0,np.cumsum(counts)]
    bounds=np.r_[0,np.cumsum(np.repeat(lengths,8))]
    assert first[-1]==len(lengths) and bounds[-1]==total
    return arrays, [v for k,v in sorted(families.items())], (first,bounds)


def sample(rng,families,lookup,multiple):
    first,bounds=lookup
    n=original.BATCH
    family=rng.integers(len(families),size=n)
    parent=np.empty(n,np.int32)
    for i,options in enumerate(families):
        mask=family==i
        parent[mask]=rng.choice(options,int(mask.sum()))
    uniform=rng.random(n)
    route=first[parent].copy()
    if multiple:
        route+=(uniform*(first[parent+1]-route)).astype(np.int64)
    key=route*8+rng.integers(8,size=n)
    return bounds[key]+(rng.random(n)*(bounds[key+1]-bounds[key])).astype(np.int64)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"trace-loops/complete.json").exists() and torch.cuda.is_available()
    reg=register()
    assert read(OUT/"check-v2.json")["driver"]==reg["driver"]
    data,families,lookup=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for budget in original.STEPS:
        for arm in ARMS:
            root=OUT/arm
            course.register(root/"registration.json",dict(arm=arm,data=digest(OUT/"data.json"),common=digest(OUT/"training-registration-v2.json")))
            def draw(rng,groups,offsets):
                return sample(rng,groups,offsets,arm=="multiple")
            with patch.object(original,"OUT",root),patch.object(original,"PARENT",ACTOR),patch.object(original,"draw",draw):
                p=original.train("warm",budget,data,families,lookup,held)
            points.append(dict(arm=arm,step=budget,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                             **{b:p["probe"][b]["wins"] for b in ("native","d32","d16")}))
    del data
    nominees={"repeat-"+arm:max((p for p in points if p["arm"]==arm),
                 key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for arm in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    def parent(p):
        return OUT/p["arm"]/"models/warm"/str(p["step"])
    outcomes=transfer_nominees(nominees,ONLINE,parent)
    if outcomes is None:
        return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration-v2.json"),nominees=digest(OUT/"nominations.json"),outcomes=outcomes))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
