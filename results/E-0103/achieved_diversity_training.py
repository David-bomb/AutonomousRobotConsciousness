"""Расширить число финишей на каждом расстоянии в курсе, давшем 34/100."""
from hashlib import blake2b
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import achieved_elite as earlier
from achieved_goal_diversity import OUT
from consensus_student import Joined
import elite_initializer as original
from frontier_data import FOLDER
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read
from repeated_ride_training import PackedGrids

ARMS=("one-extra","all-extra")
BUDGETS=earlier.FIRST+earlier.EXTRA
ONLINE=earlier.ONLINE


def register():
    inv=read(OUT/"inventory.json")
    assert inv["eligible"]
    base=earlier.register()
    control=read(earlier.OUT/"complete.json")
    assert max(r["dev"] for r in control["outcomes"] if r["origin"]=="own-achieved-more")==34
    spec=dict(driver=digest(Path(__file__)),bank=digest(OUT/"inventory.json"),packer=digest(OUT/"pack-registration.json"),
              original_registration=digest(earlier.OUT/"registration.json"),original_control=digest(earlier.OUT/"complete.json"),
              original_weights=base["start_weights"],original_adam=base["start_state"],original_steps=8192,seed=SEED,device="cuda",
              budgets=BUDGETS,online=ONLINE,preparer=digest(HERE/"elite_initializer.py"),transfer=digest(HERE/"own_grpo_transfer.py"),
              design="Exact 8192-step precursor weights, Adam, NumPy RNG and accumulated preparation loss that led to online34. Reuse its original 48 native + 48 old hindsight selection stream. For each of those 48 hindsight examples with an exact-parent, exact-native-distance alternative, independently replace with probability 1/2. One-extra arm always uses the first registered eligible extra; all-extra arm samples uniformly among up to three. Same replacement coin, old goal stratum, parent, orientation and relative time in both. Old archived one-goal continuation is the shared control. All 1865 strata remain; every geometric change is limited to the floor-cell endpoint. Replay-only preparatory CE on actual positive actions. A full single greedy native policy is evaluated on standard dev.",
              promotion="Use the same cumulative 12288/16384/24576/32768 preparation budgets as the archived control. Select each by held native40, d32, d16, lower budget. Both go through fresh online GRPO at G4, 16 starts, lr .000025 and all four registered online budgets, on the same retry-uniform task sampler. If a treatment exceeds 34, compare strongest to the original one-goal nominee on seed+1 through its best budget.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def load():
    native,families,bounds,old,nested,offsets=earlier.datasets()
    n=len(native["grids"])
    m=int(offsets[-1])
    fields=("grids","geometry","local","action","reward")
    prior={k:earlier.Column(native[k],old["packed_grid" if k=="grids" else k],k=="grids") for k in fields}
    meta=read(OUT/"data.json")
    total=meta["states"]
    extra={}
    lengths=[]
    ids=[]
    start=0
    for i,chunk in enumerate(meta["shards"]):
        path=OUT/"shards"/f"{i:03d}.npz"
        assert digest(path)==chunk["sha"] and all(nr==1 for nr in chunk["per_parent"])
        end=start+chunk["states"]
        with np.load(path,allow_pickle=False) as shard:
            for name in shard.files:
                v=shard[name]
                if name not in extra: extra[name]=np.empty((total,*v.shape[1:]),v.dtype)
                extra[name][start:end]=v
        ids.extend(chunk["ids"])
        lengths.extend(chunk["lengths"])
        start=end
    assert ids==meta["ids"] and start==total==8*sum(lengths)
    extra["grids"]=PackedGrids(extra.pop("packed_grid"))
    joined={k:Joined(prior[k],extra[k],n+m) for k in fields}
    index={t:i for i,t in enumerate(ids)}
    original_ids=read(earlier.OUT/"data-registration.json")["tasks"]
    assert set(meta["options"])==set(original_ids)
    options=[[index[k] for k in meta["options"][t]] for t in original_ids]
    new_bounds=np.r_[0,np.cumsum(np.repeat(lengths,8))]
    return joined,(families,bounds,n,nested,offsets,options,new_bounds)


def replace_indices(indices,opts,arm):
    _,_,n,_,offsets,options,new_bounds=opts
    if arm not in ARMS: raise ValueError(arm)
    out=indices.copy()
    entropy=blake2b(indices.astype("<i8").tobytes(),digest_size=16,person=b"E103-goal-count").digest()
    rng=np.random.default_rng(int.from_bytes(entropy,"little"))
    coin,choose=rng.random((2,48))
    for j,z in enumerate(indices[48:]-n):
        key=np.searchsorted(offsets[1:],z,side="right")
        group,ori=divmod(key,8)
        alts=options[group]
        if coin[j]>=.5 or not alts: continue
        picked=alts[0 if arm=="one-extra" else int(choose[j]*len(alts))]
        code=8*picked+ori
        frac=(z-offsets[key]+.5)/(offsets[key+1]-offsets[key])
        out[48+j]=n+offsets[-1]+new_bounds[code]+int(frac*(new_bounds[code+1]-new_bounds[code]))
    return out


def draw(rng,opts,arm):
    f,b,n,nested,offsets,_,_=opts
    return replace_indices(earlier.draw_mixed(rng,f,b,n,nested,offsets),opts,arm)


def check():
    spec=register()
    data,opts=load()
    f,b,n,nested,offsets,options,nb=opts
    rng=np.random.default_rng(SEED)
    replaced=distinct=0
    for _ in range(500):
        base=earlier.draw_mixed(rng,f,b,n,nested,offsets)
        one,more=(replace_indices(base,opts,a) for a in ARMS)
        assert np.array_equal(one[:48],base[:48]) and np.array_equal(more[:48],base[:48])
        mask=one>=n+offsets[-1]
        assert np.array_equal(mask,more>=n+offsets[-1]) and np.array_equal(one[~mask],base[~mask]) and np.array_equal(more[~mask],base[~mask])
        old=base[mask]-n
        keys=np.searchsorted(offsets[1:],old,side="right")
        target=(old-offsets[keys]+.5)/(offsets[keys+1]-offsets[keys])
        for mode,idx in zip(ARMS,(one,more),strict=True):
            z=idx[mask]-n-offsets[-1]
            alt=np.searchsorted(nb[1:],z,side="right")
            assert np.array_equal(alt%8,keys%8)
            assert all(a//8 in options[k//8] and (mode!="one-extra" or a//8==options[k//8][0]) for a,k in zip(alt,keys,strict=True))
            span=nb[alt+1]-nb[alt]
            assert np.all(abs((z-nb[alt]+.5)/span-target)<=.5/span+1e-12)
            assert np.all(data["reward"][idx]>=.849999)
        replaced+=int(mask.sum())
        distinct+=int((one!=more).sum())
    assert replaced>0 and distinct>0
    course.register(OUT/"training-check.json",dict(driver=spec["driver"],native_exact=24000,hindsight=24000,replaced=replaced,
                    different_alternative=distinct,data=digest(OUT/"data.json")))
    print("Matched diversity training samples",replaced,distinct,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and spec["driver"]==read(OUT/"training-check.json")["driver"]
    data,opts=load()
    held=read(FOLDER/"probe.json")
    old_reg=earlier.register()
    points=[]
    for b in BUDGETS:
        for a in ARMS:
            root=OUT/a
            course.register(root/"registration.json",dict(common=digest(OUT/"training-registration.json"),data=digest(OUT/"data.json"),arm=a))
            earlier.seed_state(root,old_reg)
            def sample(rng,options,unused): return draw(rng,options,a)
            with patch.object(original,"OUT",root),patch.object(original,"draw",sample):
                r=original.train("warm",b,data,opts,None,held)
            points.append(dict(arm=a,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={a:max((r for r in points if r["arm"]==a),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    results={}
    for a,r in nominees.items():
        results[a]=transfer("goal-count-"+a,OUT/a/"models/warm"/str(r["step"]),ONLINE)
        if (HERE/"verified-target.json").exists(): return
    winner,peak=max(((a,p) for a,items in results.items() for p in items),key=lambda x:(x[1]["dev"],x[1]["stage"],-x[1]["budget"]))
    if peak["dev"]>34:
        control=read(earlier.OUT/"nominations.json")["nominees"]["own-achieved-more"]
        budgets=[k for k in ONLINE if k<=peak["budget"]]
        for tag,parent in ((winner,OUT/winner/"models/warm"/str(nominees[winner]["step"])),
                           ("original",earlier.OUT/control["arm"]/"models/warm"/str(control["step"]))):
            results[tag+"-repeat"]=transfer("goal-count-"+tag,parent,budgets,SEED+1)
            if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
