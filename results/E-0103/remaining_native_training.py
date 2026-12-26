"""После повторов на исходных неудачах сравнить покрытие 703 и 725 собственных финишей."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import elite_initializer as trainer
import repeated_ride_training as packed
from archive_achieved_peak import PARENT
from frontier_data import FOLDER,shape
from own_grpo_transfer import transfer
from protocol import HERE,SEED,course,digest,read
from remaining_native_rollouts import BANK,OUT as ACQUIRED
from repeated_ride_data import CHUNK,write_shard

OUT=HERE/"remaining-native-training"
ARMS=("base703","uniform725","retry725")
ONLINE=(4096,16384,65536,131072)


def register():
    extra=read(ACQUIRED/"result.json")
    assert extra["training_eligible"] and extra["coverage"]==725
    spec=dict(code=digest(Path(__file__)),bank=digest(BANK/"result.json"),additional=digest(ACQUIRED/"result.json"),
              train=digest(FOLDER/"train.json"),pack=digest(HERE/"repeated_ride_data.py"),trainer=digest(HERE/"elite_initializer.py"),
              weights=digest(PARENT/"weights.pt"),seed=SEED,device="cuda",prep=trainer.STEPS,online=ONLINE,
              design="Same online34, fresh Adam .0001, T=.25, 96 observed actions per return-weighted CE update. Freeze "
              "the same shortest complete original successful tape on every one of the baseline 703 geometries. Add one "
              "individually certified new native win on each of the 22 older failures from the completed nested rollout "
              "comparison. Compare old only, expanded uniform within family and expanded with a minimum 25% conditional "
              "share of those newly solvable maps in families that have them. Same family, old and new parent draws, "
              "orientation and relative position per sample across arms. No oversampling of families, validation parent or "
              "extra updates. Keep 40 held + stage100 + dev100 geometries excluded. Choose each nominee by held native40, "
              "d32, d16, lower effective update count; transfer every nominee to the same G4 16-start GRPO. Count CPU "
              "collection, preparation and gradient-bearing online commands separately.")
    course.register(OUT/"registration.json",spec)
    return spec


def prepare():
    spec=register()
    old=read(BANK/"result.json")["best"]
    new=read(ACQUIRED/"result.json")["new"]
    assert len(old)==703 and len(new)==22 and not old.keys()&new.keys()
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    wins={t:[v["record"]] for t,v in (old|new).items()}
    ids=sorted(wins)
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    shards=[]
    for i in range(0,len(ids),CHUNK):
        if (HERE/"verified-target.json").exists(): return
        group=ids[i:i+CHUNK]
        path=OUT/"shards"/f"{i//CHUNK:03d}.npz"
        receipt=path.with_suffix(".json")
        if not receipt.exists(): course.register(receipt,write_shard(path,group,tasks,wins,excluded))
        m=read(receipt)
        assert m["ids"]==group and digest(path)==m["sha"] and m["lengths"]==[wins[t][0]["steps"] for t in group]
        shards.append(m)
    course.register(OUT/"data.json",dict(registration=digest(OUT/"registration.json"),selected=ids,shards=shards,
                    counts=dict(states=sum(m["states"] for m in shards),maps=len(ids),rides=8*len(ids))))
    data,families,bounds=load()
    streams=[np.random.default_rng(SEED) for _ in ARMS]
    exposure=np.zeros(3,np.int64)
    covered=[set() for _ in ARMS]
    for _ in range(500):
        draws=[sample(g,families,bounds,a) for g,a in zip(streams,ARMS,strict=True)]
        for j,(indices,parent,adding) in enumerate(draws):
            assert np.all(data["reward"][indices]>=.849999)
            exposure[j]+=int(adding.sum())
            covered[j].update(parent.tolist())
        a,b,c=draws
        assert np.all(~b[2]|c[2]) and np.array_equal(a[0][~b[2]],b[0][~b[2]]) and np.array_equal(b[0][b[2]],c[0][b[2]])
        assert np.array_equal(a[0][~c[2]],c[0][~c[2]])
    assert exposure[0]==0<exposure[1]<exposure[2] and list(map(len,covered))==[703,725,725]
    course.register(OUT/"check.json",dict(code=spec["code"],data=digest(OUT/"data.json"),maps=list(map(len,covered)),
                    sampled_new=exposure.tolist(),draws=500*trainer.BATCH))
    print("New native learning banks packed and checked",len(ids),exposure.tolist(),flush=True)


def load():
    with patch.object(packed,"OUT",OUT):
        data,family_indices,(first,bounds)=packed.load()
    assert np.array_equal(first,np.arange(726))
    ids=read(OUT/"data.json")["selected"]
    new=read(ACQUIRED/"result.json")["new"]
    families=[(np.asarray([i for i in group if ids[i] not in new]),np.asarray([i for i in group if ids[i] in new],dtype=np.int32)) for group in family_indices]
    assert all(len(a) for a,b in families)
    return data,families,bounds


def sample(rng,families,bounds,arm):
    family=rng.integers(len(families),size=trainer.BATCH)
    old_q,new_q,gate,q=rng.random((4,trainer.BATCH))
    orientation=rng.integers(8,size=trainer.BATCH)
    parents=np.empty(trainer.BATCH,dtype=np.int32)
    adding=np.zeros(trainer.BATCH,dtype=bool)
    for i,(old,new) in enumerate(families):
        mask=family==i
        parents[mask]=old[(old_q[mask]*len(old)).astype(np.int32)]
        if not len(new) or arm=="base703": continue
        share=len(new)/(len(old)+len(new))
        if arm=="retry725": share=max(share,.25)
        selected=mask & (gate<share)
        adding[selected]=True
        parents[selected]=new[(new_q[selected]*len(new)).astype(np.int32)]
    key=parents*8+orientation
    times=bounds[key]+(q*(bounds[key+1]-bounds[key])).astype(np.int64)
    return times,parents,adding


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert read(OUT/"check.json")["code"]==spec["code"] and torch.cuda.is_available()
    data,families,bounds=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for budget in trainer.STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,common=digest(OUT/"registration.json"),data=digest(OUT/"data.json")))
            def draw(rng,fs,b): return sample(rng,fs,b,arm)[0]
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",PARENT),patch.object(trainer,"draw",draw):
                p=trainer.train("warm",budget,data,families,bounds,held)
            points.append(dict(arm=arm,step=budget,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                               **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={a:max((p for p in points if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    outcomes={}
    for a,p in nominees.items():
        outcomes[a]=transfer("original-retry-"+a,OUT/a/"models/warm"/str(p["step"]),ONLINE)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--prepare"]: prepare()
    else: main()
