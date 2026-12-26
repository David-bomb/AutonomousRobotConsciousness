"""Отделить расширение исходных карт от добавления физически обратимых направлений."""
from pathlib import Path
from review_revision import revised
from transfer_nominees import transfer_nominees
from unittest.mock import patch

import numpy as np
import torch

from consensus_student import Joined
import elite_initializer as original
from expanded_elite import load as load_base
from frontier_data import FOLDER
from iterated_native_data import OUT
from leader_frontier import ACTOR
from protocol import HERE, SEED, course, digest, read
from repeated_ride_training import PackedGrids

ONLINE=(4096,16384,65536,131072)


def register():
    spec=dict(driver=digest(Path(__file__)),preparer=digest(HERE/"elite_initializer.py"),
              data_plan=digest(OUT/"data-registration.json"),donor=digest(ACTOR/"weights.pt"),seed=SEED,
              batch=96,lr=.0001,T=.25,steps=original.STEPS,device="cuda",
              match="Fresh warm start from online28 for all arms. Base 573 versus all original maps after second acquisition, one successful native route per map. When direction gate passes, take two additional copies of the full bank. In both, on half the draws from the same eligible parent replace the original tape with a verified trip on a common undirected route, using original A->B in one arm and swapped B->A in the other. The paired routes have equal length, and the same orientation and relative time draw. Preserve terminal rewards and both initial stock levels for each actual direction.",
              transfer="Rank each preparation arm by held native40, d32, d16, lower update count. Each selected model gets online GRPO at G4/16 pooled starts, fresh Adam .000025 through four registered budgets. Original A,B,stocks,policy inputs and native terminal rule at dev/stage.",
              online=ONLINE)
    return revised(OUT/"training-registration.json",OUT/"training-registration-v2.json",spec,"driver")


def load():
    raw,bounds,_,banks=load_base()
    data=read(OUT/"data.json")
    plan=read(OUT/"banks.json")
    old=banks["old"]+banks["added"]
    assert old==plan["old"] and data["banks"]==digest(OUT/"banks.json")
    ids=old+plan["added"]
    native={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    fields=("grids","geometry","local","action","reward")
    joined={k:raw[k] for k in fields}
    sizes=list(np.diff(bounds))
    total=int(bounds[-1])
    index={}
    for kind in ("added","paired-forward","paired-reverse"):
        if kind not in data["groups"]: continue
        meta=data["groups"][kind]
        extra={}
        positions={}
        offset=0
        for i,chunk in enumerate(meta["shards"]):
            path=OUT/kind/f"{i:03d}.npz"
            assert digest(path)==chunk["sha"] and all(n==1 for n in chunk["per_parent"])
            stop=offset+chunk["states"]
            with np.load(path,allow_pickle=False) as shard:
                for k in shard.files:
                    v=shard[k]
                    if k not in extra: extra[k]=np.empty((meta["states"],*v.shape[1:]),dtype=v.dtype)
                    extra[k][offset:stop]=v
            for tid,steps in zip(chunk["ids"],chunk["lengths"],strict=True):
                positions[tid]=len(sizes)//8
                sizes.extend([steps]*8)
            offset=stop
        assert offset==meta["states"] and len(positions)==meta["parents"]
        extra["grids"]=PackedGrids(extra.pop("packed_grid"))
        joined={k:Joined(joined[k],extra[k],total) for k in fields}
        total+=offset
        index[kind]=positions
    bounds=np.r_[0,np.cumsum(sizes)]
    assert bounds[-1]==total
    if "added" in index:
        assert [index["added"][t] for t in plan["added"]]==list(range(len(old),len(ids)))
    def options(n,kind=None):
        fam={}
        replacements=np.full(n,-1,np.int32)
        for i,tid in enumerate(ids[:n]):
            fam.setdefault(native[tid]["family"],[]).append(i)
            if kind is not None: replacements[i]=index[kind].get(tid,-1)
        return [v for k,v in sorted(fam.items())],replacements
    arms={"base":options(len(old))}
    if plan["expansion_eligible"]: arms["expanded"]=options(len(ids))
    if plan["twins_eligible"]:
        for kind in ("paired-forward","paired-reverse"): arms[kind]=options(len(ids),kind)
    return joined,arms,bounds,index,ids


def sample(rng,options,bounds):
    fam,replacements=options
    n=original.BATCH
    choices=rng.integers(len(fam),size=n)
    parent=np.empty(n,np.int32)
    for i,ids in enumerate(fam):
        mask=choices==i
        parent[mask]=rng.choice(ids,int(mask.sum()))
    alt=replacements[parent]
    take=(rng.random(n)<.5)&(alt>=0)
    route=np.where(take,alt,parent)
    k=8*route+rng.integers(8,size=n)
    return bounds[k]+(rng.random(n)*(bounds[k+1]-bounds[k])).astype(np.int64)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    assert (HERE/"consensus-student/complete.json").exists() and torch.cuda.is_available()
    spec=register()
    assert read(OUT/"check-v2.json")["driver"]==spec["driver"]
    data,arms,bounds,_,_=load()
    if len(arms)==1:
        course.register(OUT/"complete.json",dict(reason="No eligible expansion or direction contrast",data=digest(OUT/"data.json")))
        return
    held=read(FOLDER/"probe.json")
    points=[]
    for b in original.STEPS:
        for arm,opts in arms.items():
            root=OUT/"models"/arm
            course.register(root/"registration.json",dict(arm=arm,data=digest(OUT/"data.json"),common=digest(OUT/"training-registration-v2.json")))
            with patch.object(original,"OUT",root),patch.object(original,"PARENT",ACTOR),patch.object(original,"draw",sample):
                p=original.train("warm",b,data,opts,bounds,held)
            points.append(dict(arm=arm,step=b,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={"iter-"+a:max((p for p in points if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in arms}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    def parent(p):
        return OUT/"models"/p["arm"]/"models/warm"/str(p["step"])
    outcomes=transfer_nominees(nominees,ONLINE,parent)
    if outcomes is None:
        return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration-v2.json"),nominations=digest(OUT/"nominations.json"),outcomes=outcomes))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    else: main()
