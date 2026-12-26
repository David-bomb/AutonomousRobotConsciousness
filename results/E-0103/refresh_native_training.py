"""Отделить качество своих поездок от расширения их покрытия на исходных стартах."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from archive_achieved_peak import PARENT
from consensus_student import Joined
import elite_initializer as original
from expanded_elite import load as load_first_573
from frontier_data import FOLDER
from iterated_native_data import OUT as FORMER
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read
from refresh_native_inventory import OUT
from repeated_ride_training import PackedGrids

ARMS=("original","shorter","expanded")
ONLINE=(4096,16384,65536,131072)


def register():
    spec=dict(code=digest(Path(__file__)),inventory=digest(OUT/"result.json"),pack=digest(OUT/"pack-registration.json"),
              previous=digest(FORMER/"data.json"),preparation=digest(HERE/"elite_initializer.py"),
              transfer=digest(HERE/"own_grpo_transfer.py"),weights=digest(PARENT/"weights.pt"),seed=SEED,device="cuda",
              lr=.0001,T=.25,batch=96,preparation_steps=original.STEPS,online=ONLINE,
              design="Same frozen online34 with fresh Adam. Compare one historical native success per original 655 parents; the same 655 with exactly 122 substantially shorter actual successes; then that shorter bank plus the 25 newly solved original starts. All separately verified, eight physical orientations, original stock settings. Two equal-size arms get the same family, parent, orientation and continuous time-quantile draws. Never provide the action sequence at eval. Rank nominees by held native40, d32, d16, lower budget. Transfer all three into online 4-rollout GRPO with 16 starts and fresh Adam at .000025. Separate adaptation from online command counts.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def load():
    base,bounds,_,banks=load_first_573()
    ids=banks["old"]+banks["added"]
    assert len(ids)==573
    fields=("grids","geometry","local","action","reward")
    data={k:base[k] for k in fields}
    sizes=list(np.diff(bounds))
    inv=read(OUT/"result.json")
    chunks=[(FORMER/"added",m,i) for i,m in enumerate(read(FORMER/"data.json")["groups"]["added"]["shards"])]
    chunks.extend((OUT/"shards",m,i) for i,m in enumerate(read(OUT/"data.json")["shards"]))
    total=sum(m["states"] for root,m,i in chunks)
    arrays={}
    offset=0
    replace={}
    for root,m,i in chunks:
        path=root/f"{i:03d}.npz"
        assert digest(path)==m["sha"] and all(n==1 for n in m["per_parent"])
        end=offset+m["states"]
        with np.load(path,allow_pickle=False) as shard:
            for name in shard.files:
                v=shard[name]
                if name not in arrays: arrays[name]=np.empty((total,*v.shape[1:]),v.dtype)
                arrays[name][offset:end]=v
        for tid,steps in zip(m["ids"],m["lengths"],strict=True):
            route=len(sizes)//8
            if root==FORMER/"added": ids.append(tid)
            else: replace[tid]=route
            sizes.extend([steps]*8)
        offset=end
    assert offset==total and len(set(ids))==len(ids)==655 and set(replace)==set(inv["shortened"]+inv["new"])
    arrays["grids"]=PackedGrids(arrays.pop("packed_grid"))
    joined={k:Joined(data[k],arrays[k],int(bounds[-1])) for k in fields}
    extent=np.r_[0,np.cumsum(sizes)]
    assert extent[-1]==bounds[-1]+total
    labels={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    all_ids=ids+inv["new"]
    opts={}
    for arm in ARMS:
        active=all_ids if arm=="expanded" else ids
        families={}
        routes=[]
        for i,tid in enumerate(active):
            routes.append(replace.get(tid,i) if arm!="original" else i)
            families.setdefault(labels[tid],[]).append(i)
        opts[arm]=([f for _,f in sorted(families.items())],np.asarray(routes),extent)
    return joined,opts,all_ids


def draw_detail(rng,options):
    families,routes,bounds=options
    f=rng.integers(len(families),size=original.BATCH)
    parents=np.empty(len(f),np.int32)
    for i,choices in enumerate(families):
        hits=f==i
        parents[hits]=rng.choice(choices,int(hits.sum()))
    ori=rng.integers(8,size=len(f))
    fraction=rng.random(len(f))
    route=routes[parents]
    key=route*8+ori
    idx=bounds[key]+(fraction*(bounds[key+1]-bounds[key])).astype(np.int64)
    return idx,parents,ori,fraction,route


def sample(rng,options,unused):
    return draw_detail(rng,options)[0]


def check():
    spec=register()
    data,opts,ids=load()
    inv=read(OUT/"result.json")
    changed=set(inv["shortened"])
    rn=[np.random.default_rng(SEED) for a in ARMS]
    shortened=new=0
    covered=set()
    for _ in range(500):
        a,b,c=[draw_detail(g,opts[arm]) for g,arm in zip(rn,ARMS,strict=True)]
        for j in (1,2,3): assert np.array_equal(a[j],b[j])
        mask=np.asarray([ids[k] in changed for k in a[1]])
        assert np.array_equal(mask,b[4]!=a[4]) and np.array_equal(a[0][~mask],b[0][~mask])
        shortened+=int(mask.sum())
        new+=int((c[1]>=655).sum())
        covered.update(c[1])
        for row in (a,b,c): assert np.all(data["reward"][row[0]]>=.849999)
    assert shortened>0 and new>0 and len(covered)==680
    course.register(OUT/"training-check.json",dict(code=spec["code"],pairs=500*original.BATCH,shortened_examples=shortened,
                    expanded_examples=new,all_maps=len(covered),data=digest(OUT/"data.json")))
    print("Matched native preparations",len(covered),shortened,new,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert read(OUT/"training-check.json")["code"]==spec["code"] and torch.cuda.is_available()
    data,opts,_=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for b in original.STEPS:
        for a in ARMS:
            root=OUT/"models"/a
            course.register(root/"registration.json",dict(common=digest(OUT/"training-registration.json"),data=digest(OUT/"data.json"),arm=a))
            with patch.object(original,"OUT",root),patch.object(original,"PARENT",PARENT),patch.object(original,"draw",sample):
                r=original.train("warm",b,data,opts[a],None,held)
            points.append(dict(arm=a,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={a:max((r for r in points if r["arm"]==a),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    results={}
    for a,r in nominees.items():
        results[a]=transfer("native-archive-"+a,OUT/"models"/a/"models/warm"/str(r["step"]),ONLINE)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
