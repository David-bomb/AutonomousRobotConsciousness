"""Фаза 81. Смена только ленты успешных действий на тех же картах."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

import elite_initializer as prep
from frontier_data import FOLDER
import iterated_native as base
from leader_frontier import ACTOR
from protocol import HERE, SEED, course, digest, read
from repeated_ride_training import PackedGrids
from service_diagonal_data import OUT
from transfer_nominees import transfer_nominees

ARMS=(("diagonal","warm"),("raw","cold"),("diagonal","cold"))
TARGET=HERE/"verified-target.json"


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
              data=digest(OUT/"data.json"),source=digest(base.OUT/"data.json"),control=digest(base.OUT/"complete.json"),
              train=digest(FOLDER/"train.json"),probe=digest(FOLDER/"probe.json"),
              code={f:digest(HERE/f) for f in ("elite_initializer.py","iterated_native.py","transfer_nominees.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py","service_diagonal_data.py")},
              arms=ARMS,batch=prep.BATCH,steps=prep.STEPS,lr=.0001,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
              design="Same native train ids, orientation and relative time draw as iter-expanded. Replace eligible action pairs in successful recording with one physically valid diagonal. Fresh observations from A, actual terminal reward, no action masking. Cold raw vs cold modified, online28 raw control reused vs online28 modified. Choose preparation on native40, d32, d16, then lower step. Transfer into pooled online GRPO, stop on verified dev>=50.")
    course.register(OUT/"registration.json",spec)
    return spec


def load():
    raw,arms,bounds,_,ids=base.load()
    info=read(OUT/"data.json")
    assert info["source"]==digest(OUT/"diagnosis.json")
    assert read(OUT/"diagnosis.json")["eligible"]
    total=info["states"]
    store={}
    start=0
    lengths=[]
    order=[]
    for part in info["shards"]:
        path=OUT/"shards"/part["path"]
        assert digest(path)==part["sha"]
        after=start+part["states"]
        with np.load(path,allow_pickle=False) as data:
            for k,v in data.items():
                if k not in store: store[k]=np.empty((total,*v.shape[1:]),dtype=v.dtype)
                store[k][start:after]=v
        order.extend(part["ids"])
        lengths.extend(part["lengths"])
        start=after
    assert start==total==8*sum(lengths) and order==ids and len(ids)==len(lengths)==655
    assert len(arms["expanded"][0])==10
    assert np.all(arms["expanded"][1]==-1)
    store["grids"]=PackedGrids(store.pop("packed_grid"))
    shorter=np.r_[0,np.cumsum(np.repeat(lengths,8))]
    assert np.all(np.diff(shorter)<=np.diff(bounds[:len(shorter)]))
    return dict(raw=(raw,bounds),diagonal=(store,shorter)),arms["expanded"],ids


def check():
    spec=register()
    data,opts,ids=load()
    first=np.random.default_rng(SEED)
    second=np.random.default_rng(SEED)
    n=diag=ordinary=0
    raw,bounds=data["raw"]
    alt,shorter=data["diagonal"]
    for _ in range(500):
        u=base.sample(first,opts,bounds)
        v=base.sample(second,opts,shorter)
        a=np.searchsorted(bounds[1:],u,side="right")
        b=np.searchsorted(shorter[1:],v,side="right")
        assert np.array_equal(a,b) and first.bit_generator.state==second.bit_generator.state
        n+=len(a)
        assert np.array_equal(raw["geometry"][u][:,2:],alt["geometry"][v][:,2:])
        diag+=int((alt["action"][v]>=4).sum())
        ordinary+=int((raw["action"][u]>=4).sum())
        assert np.all(alt["reward"][v]>=raw["reward"][u]-1e-6)
    assert diag>ordinary and n==48000
    ref=[p for p in read(base.OUT/"complete.json")["outcomes"] if p["origin"]=="iter-expanded"]
    assert [p["budget"] for p in ref]==list(base.ONLINE)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),pairs=n,raw=ordinary,modified=diag,
        orientations=len(ids)*8,physical_states=int(shorter[-1]),control=ref))
    print("Paired draws",n,ordinary,diag,flush=True)


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"service-time-sampling/complete.json").exists() and torch.cuda.is_available()
    spec=register()
    verified=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and verified["registration"]==digest(OUT/"registration.json")
    data,opts,ids=load()
    held=read(FOLDER/"probe.json")
    results=[]
    for step in prep.STEPS:
        for mode,origin in ARMS:
            dest=OUT/mode/origin
            course.register(dest/"registration.json",dict(common=verified["registration"],mode=mode,origin=origin,check=digest(OUT/"check.json")))
            with patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",ACTOR),patch.object(prep,"draw",base.sample):
                p=prep.train(origin,step,data[mode][0],opts,data[mode][1],held)
            results.append(dict(mode=mode,origin=origin,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={"diagonal-"+mode+"-"+origin:max((p for p in results if p["mode"]==mode and p["origin"]==origin),
        key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for mode,origin in ARMS}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))
    def parent(p):
        return OUT/p["mode"]/p["origin"]/"models"/p["origin"]/str(p["step"])
    outcomes=transfer_nominees(nominees,base.ONLINE,parent)
    if outcomes is not None and not TARGET.exists():
        course.register(OUT/"complete.json",dict(registration=verified["registration"],control=verified["control"],outcomes=outcomes))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: main()
    else: raise SystemExit("Use --check or no arguments")
