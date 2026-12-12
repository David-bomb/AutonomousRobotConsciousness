"""Подготовить дополнительные успешные наблюдения без копирования исходного набора 428 карт."""
from collections import defaultdict
from pathlib import Path
import random

import numpy as np

from elite_data import CHUNK, OUT as BASE
from frontier_data import FOLDER, shape
from orientation_exploration import OUT as EXPLORATION
from policy_impl import SIDE, encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed

OUT=HERE/"expanded-elite"


def register_plan():
    spec=dict(original=digest(BASE/"data.json"),old_registration=digest(BASE/"registration.json"),
              acquisition=digest(EXPLORATION/"expansion-registration.json"),native_train=digest(FOLDER/"train.json"),
              gate="At least 50 new physically solved maps from at least four families and a base warm prepared snapshot with native dev>25 independently replayed and >=5/40 held native finishes.",
              sizes="Baseline 428. When more than 72 new maps are available add an intermediate size of exactly 500 with 72 new maps selected by family round-robin in seeded shuffled decks. Also use all new maps. Keep all original 428 in every bank.",
              augmentation="Use each recovered native route with the identical eight physical orientations and original registered encoder. A map's reward and path come from its own actual finish. Additional maps were harder for the archived policies; size and composition change together.",
              data_driver=digest(Path(__file__)))
    course.register(OUT/"data-plan.json",spec)
    return spec


def main():
    plan=register_plan()
    expansion=read(EXPLORATION/"expansion-result.json")
    new=expansion["new_native_wins"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    old=read(BASE/"data-registration.json")["parents"]
    assert len(old)==428 and set(old).isdisjoint(new) and set(new)<=tasks.keys()
    families=defaultdict(list)
    for tid,receipt in new.items():
        families[receipt["family"]].append(tid)
    qualified=[p for p in (BASE/"models/warm").glob("*/dev-native-cpu-replay.json")
               if read(p)["dev"]>25 and read(p.parent/"summary.json")["probe"]["native"]["wins"]>=5]
    if len(new)<50 or len(families)<4 or not qualified:
        course.register(OUT/"complete.json",dict(reason="Data acquisition or prior preparation did not meet registered gate",
                        new_maps=len(new),families=len(families),qualified_prior=bool(qualified)))
        return
    order=[]
    decks={fam:random.Random("E103-expanded/"+fam).sample(sorted(v),len(v)) for fam,v in sorted(families.items())}
    while any(decks.values()):
        for deck in decks.values():
            if deck:
                order.append(deck.pop())
    assert len(order)==len(new)==len(set(order))
    sizes=([500] if len(order)>72 else [])+[len(old)+len(order)]
    course.register(OUT/"banks.json",dict(old=old,added=order,sizes=sizes,families={k:len(v) for k,v in families.items()},
                 acquisition=digest(EXPLORATION/"expansion-result.json"),plan=digest(OUT/"data-plan.json"),
                 qualified_prior=min(qualified,key=lambda p:int(p.parent.name)).parent.relative_to(HERE).as_posix()))
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    shards=[]
    for offset in range(0,len(order),CHUNK):
        tids=order[offset:offset+CHUNK]
        path=OUT/"data"/f"{offset//CHUNK:02d}.npz"
        path.parent.mkdir(parents=True,exist_ok=True)
        receipt=path.with_suffix(".json")
        if receipt.exists():
            entry=read(receipt)
            assert entry["ids"]==tids and entry["sha"]==digest(path)
            shards.append(entry)
            continue
        arrays={k:[] for k in ("grids","geometry","local","action","orientation","parent","reward")}
        for i,tid in enumerate(tids,len(old)+offset):
            source=tasks[tid]
            win=new[tid]["native"]
            assert win["name"]==source["name"] and win["status"]=="SUCCESS" and "train" in win["name"]
            for ori in range(8):
                mirror,turns=divmod(ori,4)
                row=transformed(source,turns,bool(mirror))
                assert shape(row["grid"])==source["geometry"] and source["geometry"] not in excluded
                env=course.CourseRide(row)
                mapping=action_map(turns,bool(mirror))
                for j,move in enumerate(win["commands"],1):
                    grid,geo,local=encode(env.view())
                    canvas=np.zeros((SIDE,SIDE),dtype=np.uint8)
                    canvas[:grid.shape[0],:grid.shape[1]]=grid
                    a=mapping[int(move)]
                    for k,v in zip(arrays,(canvas,geo,local,a,ori,i,win["actual_return"]),strict=True):
                        arrays[k].append(v)
                    assert env.step(a)[1]==(j==win["steps"])
                actual=env.record()
                assert all(actual[k]==win[k] for k in ("steps","actual_return","status","shortest","bumps","refuels","repairs"))
        packed={k:np.asarray(v,dtype=t) for (k,v),t in zip(arrays.items(),(np.uint8,np.int16,np.float32,np.uint8,np.uint8,np.int16,np.float32),strict=True)}
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez_compressed(file,**packed)
        tmp.replace(path)
        entry=dict(sha=digest(path),ids=tids,states=len(packed["action"]),rides=8*len(tids))
        course.register(receipt,entry)
        shards.append(entry)
    states=sum(s["states"] for s in shards)
    assert states==8*sum(new[tid]["native"]["steps"] for tid in order)
    course.register(OUT/"data.json",dict(banks=digest(OUT/"banks.json"),original_data=plan["original"],new_shards=shards,
                    added_states=states,added_rides=8*len(new)))
    print("New source maps",len(new),"registered sizes",sizes,"added samples",states,flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register_plan()
    else:
        main()
