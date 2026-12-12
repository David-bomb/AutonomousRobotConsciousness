"""Подтвердить каждую команду сокращённых лент во всех ориентациях и построить индекс выборки."""
from pathlib import Path

import numpy as np

from expanded_elite import load
from expanded_elite_data import OUT as BANK
from frontier_data import FOLDER
from policy_impl import encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed
from trace_loops import OUT


def main():
    if (HERE/"verified-target.json").exists():
        return
    diagnostic=read(OUT/"result.json")
    assert diagnostic["gate"]
    arrays,bounds,_,banks=load()
    ids=banks["old"]+banks["added"]
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    course.register(OUT/"data-registration.json",dict(code=digest(Path(__file__)),experiment=digest(OUT/"result.json"),
        raw=digest(BANK/"data.json"),banks=digest(BANK/"banks.json"),ids=ids,
        design="Same 573 native starts, parent IDs, eight orientations and Navigator encoder as raw corpus. Keep only the indices certified by same-BlindView last exit. Recompute the native terminal reward for the shortened real execution. Verify every kept blind input and action against the actual rotated native simulator before sharing the raw stored tensor."))
    indices=[]
    rewards=[]
    cuts=[0]
    rides=0
    for parent,tid in enumerate(ids):
        case=read(OUT/"cases"/(tid+".json"))
        raw=case["raw"]
        picked=case["verified"] or raw
        keep=case["indices"] if case["verified"] else list(range(raw["steps"]))
        for ori in range(8):
            mirror,turns=divmod(ori,4)
            row=transformed(rows[tid],turns,bool(mirror))
            mapping=action_map(turns,bool(mirror))
            env=course.CourseRide(row)
            base=bounds[parent*8+ori]
            assert bounds[parent*8+ori+1]-base==raw["steps"]
            for step,j in enumerate(keep,1):
                idx=base+j
                cells,geo,local=encode(env.view())
                canvas=arrays["grids"][idx]
                h,w=cells.shape
                assert np.array_equal(cells,canvas[:h,:w]) and not canvas[h:].any() and not canvas[:h,w:].any()
                assert np.array_equal(geo,arrays["geometry"][idx]) and np.array_equal(local,arrays["local"][idx])
                a=mapping[int(raw["commands"][j])]
                assert arrays["action"][idx]==a and (arrays["parent"][idx],arrays["orientation"][idx])==(parent,ori)
                assert env.step(a)[1]==(step==len(keep))
                indices.append(idx)
            rec=env.record()
            assert all(rec[k]==picked[k] for k in ("success","status","steps","actual_return","shortest","bumps","refuels","repairs"))
            rewards.extend([rec["actual_return"]]*len(keep))
            cuts.append(len(indices))
            rides+=1
    assert len(indices)==diagnostic["counts"]["all"]["selected_steps"]*8 and rides==len(ids)*8
    packed=dict(indices=np.array(indices,np.int32),reward=np.array(rewards,np.float32),bounds=np.array(cuts,np.int64))
    path=OUT/"kept.npz"
    if not path.exists():
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez_compressed(file,**packed)
        tmp.replace(path)
    else:
        with np.load(path,allow_pickle=False) as copy:
            assert all(np.array_equal(v,copy[k]) for k,v in packed.items())
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),index=digest(path),
                    cases=len(ids),rides=rides,checked_encoded_states=len(indices),raw_states=len(arrays["action"])))
    print("Validated same-view corrections",len(ids),rides,len(indices),flush=True)


if __name__=="__main__":
    main()
