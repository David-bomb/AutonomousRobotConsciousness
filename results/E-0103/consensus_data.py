"""Оценки восьми ориентаций на реальных учебных наблюдениях для обучения одной сети."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from frontier_data import FOLDER
from leader_frontier import ACTOR, OUT as SOURCE
from orientation_consensus import MAPS, OUT as PILOT
from policy_impl import Navigator, SIDE, batch, encode
from protocol import HERE, course, digest, read
from rotation_probe import transformed

OUT=HERE/"consensus-student"


@torch.inference_mode()
def extract(net,row,ride):
    envs=[course.CourseRide(transformed(row,t,bool(m))) for m in (0,1) for t in range(4)]
    seen=set()
    before=[]
    taken=[]
    for i,cmd in enumerate(ride["commands"],1):
        view=envs[0].view()
        if view not in seen:
            seen.add(view)
            before.append([encode(env.view()) for env in envs])
            taken.append(int(cmd))
        for perm,env in zip(MAPS,envs,strict=True):
            assert env.step(perm[int(cmd)])[1]==(i==ride["steps"])
    for env in envs:
        rec=env.record()
        assert all(rec[k]==ride[k] for k in ("success","status","steps","bumps","actual_return","repairs","refuels"))
    arrays={k:[] for k in ("packed_grid","geometry","local","single","consensus","argmax")}
    maps=torch.tensor(MAPS)
    for offset in range(0,len(before),4):
        block=before[offset:offset+4]
        encoded=[s for orientations in block for s in orientations]
        logits=net(*batch(encoded,"cpu")).reshape(-1,8,8)
        aligned=logits.gather(2,maps[None].expand(len(block),-1,-1))
        probs=(aligned/.25).softmax(2)
        mean=probs.mean(1)
        for j,orientations in enumerate(block):
            cells,geo,local=orientations[0]
            canvas=np.zeros((SIDE,SIDE),np.uint8)
            canvas[:cells.shape[0],:cells.shape[1]]=cells
            assert taken[offset+j]==int(probs[j,0].argmax())
            for k,v in zip(arrays,(canvas[:,::2]|(canvas[:,1::2]<<4),geo,local,
                                   probs[j,0].numpy(),mean[j].numpy(),probs[j].argmax(1).numpy()),strict=True):
                arrays[k].append(v)
    return {k:np.asarray(v,dtype=t) for (k,v),t in zip(arrays.items(),(np.uint8,np.int16,np.float32,np.float32,np.float32,np.uint8),strict=True)}


def main():
    torch.set_num_threads(1)
    confirmation=read(PILOT/"selection.json")
    assert confirmation["eligible"] and confirmation["selected"]=="probabilities"
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    tags=read(SOURCE/"calibration-result.json")["labels"]
    weights=ACTOR/"weights.pt"
    course.register(OUT/"data-registration.json",dict(code=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),
        calibration=digest(SOURCE/"calibration-result.json"),confirmation=digest(PILOT/"selection.json"),weights=digest(weights),
        design="All 960 original train geometries, the certified donor's frozen greedy native ride on each map. Keep each distinct full public BlindView once per ride. Physically replay each command transformed in eight orientations until the identical native outcome. Single target is teacher probabilities at T=.25 in original orientation. Consensus target averages its eight physical views' probabilities after mapping them back to native action order. The student will see only the standard one-view input."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    shards=[]
    counts=Counter()
    for tid,row in sorted(tasks.items()):
        if (HERE/"verified-target.json").exists():
            return
        path=OUT/"shards"/(tid+".npz")
        receipt=path.with_suffix(".json")
        if not receipt.exists():
            src=SOURCE/"calibration"/(tid+".json")
            assert tags[tid]["tape"]==digest(src) and "train" in row["name"]
            original=read(src)["greedy"]
            data=extract(net,row,original)
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as file:
                np.savez_compressed(file,**data)
            tmp.replace(path)
            native=data["single"].argmax(1)
            fused=data["consensus"].argmax(1)
            assert np.allclose(data["consensus"].sum(1),1) and np.allclose(data["single"].sum(1),1)
            course.register(receipt,dict(task=tid,sha=digest(path),source=tags[tid]["tape"],states=len(fused),
                            changed=int((native!=fused).sum()),commands=original["steps"],success=original["success"]))
        entry=read(receipt)
        assert entry["sha"]==digest(path) and entry["task"]==tid
        shards.append(entry)
        counts.update(maps=1,states=entry["states"],changed=entry["changed"],commands=entry["commands"],
                      with_change=int(entry["changed"]>0),wins=entry["success"])
    assert counts["maps"]==960 and counts["wins"]==278 and counts["commands"]==88779
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),shards=shards,counts=counts))
    print("Teacher targets on native training states",dict(counts),flush=True)


if __name__=="__main__":
    main()
