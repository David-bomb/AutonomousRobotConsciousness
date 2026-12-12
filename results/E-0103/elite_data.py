"""Подготовить слепые наблюдения из успешных собственных учебных маршрутов и их симметрий."""
from pathlib import Path

import numpy as np

from frontier_data import FOLDER, shape
from native_success_inventory import OUT as ARCHIVE
from policy_impl import SIDE, encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed

OUT = HERE/"elite-initialization"
CHUNK = 16


def register():
    inventory = ARCHIVE/"success-inventory.json"
    ids = sorted(read(inventory)["best"])
    spec = dict(archive=digest(inventory), geometry_bank=digest(FOLDER/"train.json"),
                heldout=digest(FOLDER/"probe.json"), consistency=digest(ARCHIVE/"trace-consistency.json"),
                source="One shortest observed native successful trajectory per training map in the fixed tape archive; no expert or planner actions.",
                transforms="Four quarter-turns, with and without reflection. Transform real commands by the same rotation, execute every physical trip and encode each observed BlindView.",
                parents=ids, shard_parents=CHUNK, code=digest(Path(__file__)))
    course.register(OUT/"data-registration.json",spec)
    return spec


def main():
    spec = register()
    ids = spec["parents"]
    tasks = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    best = read(ARCHIVE/"success-inventory.json")["best"]
    excluded = {shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    assert len(ids)==428 and all(tasks[tid]["geometry"] not in excluded for tid in ids)
    fields = ("status","steps","success","shortest","actual_return","bumps","refuels","repairs")
    shards = []
    for offset in range(0,len(ids),CHUNK):
        root = OUT/"data"
        root.mkdir(parents=True,exist_ok=True)
        path = root/f"{offset//CHUNK:02d}.npz"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            saved = read(receipt)
            assert digest(path)==saved["sha"] and saved["ids"]==ids[offset:offset+CHUNK]
            shards.append(saved)
            continue
        arrays = {k:[] for k in ("grids","geometry","local","action","orientation","parent","reward")}
        for i, tid in enumerate(ids[offset:offset+CHUNK],offset):
            source = tasks[tid]
            record = best[tid]
            for mirror in (False,True):
                for turns in range(4):
                    row = transformed(source,turns,mirror)
                    assert row["geometry"]==shape(row["grid"]) and row["geometry"] not in excluded
                    assert "train" in row["name"] and row["fuel"]==source["fuel"] and row["health"]==source["health"]
                    mapping = action_map(turns,mirror)
                    env = course.CourseRide(row)
                    for j,move in enumerate(record["commands"],1):
                        state,geometry,local = encode(env.view())
                        grid = np.zeros((SIDE,SIDE),dtype=np.uint8)
                        grid[:state.shape[0],:state.shape[1]] = state
                        a = mapping[int(move)]
                        for k,v in zip(arrays,(grid,geometry,local,a,4*int(mirror)+turns,i,record["actual_return"]),strict=True):
                            arrays[k].append(v)
                        assert env.step(a)[1]==(j==record["steps"])
                    actual=env.record()
                    assert all(record[k]==actual[k] for k in fields)
        dtypes = (np.uint8,np.int16,np.float32,np.uint8,np.uint8,np.int16,np.float32)
        packed = {k:np.asarray(v,dtype=t) for (k,v),t in zip(arrays.items(),dtypes,strict=True)}
        n = len(packed["action"])
        assert all(len(a)==n for a in packed.values()) and ((packed["reward"]>=.85-1e-6)&(packed["reward"]<=1.)).all()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez_compressed(file,**packed)
        tmp.replace(path)
        saved = dict(sha=digest(path), ids=ids[offset:offset+CHUNK], states=n, rides=len(ids[offset:offset+CHUNK])*8)
        course.register(receipt,saved)
        shards.append(saved)
    states=sum(s["states"] for s in shards)
    assert states==8*read(ARCHIVE/"trace-consistency.json")["totals"]["actions"]
    result=dict(registration=digest(OUT/"data-registration.json"),shards=shards,states=states,rides=sum(s["rides"] for s in shards),
                source_native_states=states//8, train_only=True, trained_updates=0)
    course.register(OUT/"data.json",result)
    print("Successful native collection",len(ids),"physical symmetry replays",result["rides"],"states",states,flush=True)


if __name__=="__main__":
    main()
