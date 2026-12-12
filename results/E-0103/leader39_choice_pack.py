"""Подготовить по одной ближайшей причинной развилке на исходную карту для сети 39."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from early_family39 import LEADER
from frontier_data import FOLDER
from full_native_release_data import signature
from leader39_own_choices import OUT as OBS
from policy_impl import batch, encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed
from second_policy_decisions import orientations, save
from train_policy_drift import network

OUT=HERE/"leader39-choice-student"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    closed=read(OBS/"result.json")
    assert closed["eligible"]
    spec=dict(code=digest(Path(__file__)),measured=digest(OBS/"result.json"),train=digest(FOLDER/"train.json"),
              source=digest(LEADER/"weights.pt"),design=
              "Per original native parent choose its EARLIEST observed one-command change in terminal success "
              "under unchanged continuation by policy39. At that step, when multiple distinct alternatives change "
              "success, select the alternative with highest unmodified 39 probability, ties by action index. "
              "Each parent contributes at most one context. Remove original encoded input collisions carrying "
              "different winner/loser pairs; keep one canonical parent on exact duplicates. Physically reproduce "
              "the complete original winning and failing tapes in all eight orientations. Exclude an entire parent "
              "if its augmented encoded input conflicts with another winner/loser pair. Labels are actual observed "
              "terminal outcomes. All unrotated contexts were reached by 39 directly from A.")
    course.register(OUT/"data-registration.json",spec)
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    net=network(LEADER/"weights.pt")
    by=defaultdict(list)
    for tid,sha in sorted(closed["cases"].items()):
        if (HERE/"verified-target.json").exists(): return
        f=OBS/"cases"/(tid+".json")
        assert digest(f)==sha
        d=read(f)
        opts=[z for z in d["choices"] if z["event"]!="unchanged"]
        if not opts: continue
        i=min(z["step"] for z in opts)
        env=course.CourseRide(rows[tid])
        for a in d["base"]["commands"][:i]: assert not env.step(int(a))[1]
        v=env.view()
        scores=net(*batch([encode(v)],"cpu"))[0].tolist()
        choice=min((z for z in opts if z["step"]==i),key=lambda z:(-scores[z["alternative"]],z["alternative"]))
        assert int(np.argmax(scores))==choice["from_action"] and signature(v)==choice["signature"]
        good=choice["event"]=="helpful"
        w,l=(choice["record"],d["base"]) if good else (d["base"],choice["record"])
        assert w["success"] and not l["success"] and w["commands"][:i]==l["commands"][:i]
        by[choice["signature"]].append(dict(task=tid,step=i,helpful=good,family=rows[tid]["family"],
                    winner=int(w["commands"][i]),loser=int(l["commands"][i]),win=w,lost=l,source=sha))
    packed=[]
    metadata=[]
    removed=Counter()
    aug=defaultdict(list)
    for key,choices in sorted(by.items()):
        if (HERE/"verified-target.json").exists(): return
        if len({(c["winner"],c["loser"]) for c in choices})>1:
            removed["original_conflicts"]+=len(choices)
            continue
        removed["original_duplicates"]+=len(choices)-1
        c=min(choices,key=lambda z:(z["step"],z["task"]))
        row=rows[c["task"]]
        w,l=c["win"],c["lost"]
        tag=dict(step=c["step"],cmd=c["winner"],reward=w["actual_return"])
        vs=orientations(row,tag,w,net)
        for j,v in enumerate(vs):
            mirror,turns=divmod(j,4)
            env=course.CourseRide(transformed(row,turns,bool(mirror)))
            moves=action_map(turns,bool(mirror))
            for h,a in enumerate(l["commands"],1):
                assert env.step(moves[int(a)])[1]==(h==l["steps"])
            actual=env.record()
            assert all(actual[k]==l[k] for k in ("success","actual_return","status","shortest","steps","bumps","refuels","repairs"))
            a,b=v[3],moves[c["loser"]]
            assert a==moves[c["winner"]] and a!=b
            sig=sha256(v[0].tobytes()+np.asarray(v[1],dtype="<i2").tobytes()+v[2].astype("<f4").tobytes()).hexdigest()
            aug[sig].append((len(metadata),a,b))
            packed.append((*v,b))
        metadata.append({k:c[k] for k in ("task","step","helpful","family","winner","loser","source")})
    blocked={i for group in aug.values() if len({(a,b) for i,a,b in group})>1 for i,a,b in group}
    removed["augmented_conflicting_parents"]=len(blocked)
    keep=[j for j in range(len(metadata)) if j not in blocked]
    parents=[metadata[j] for j in keep]
    packed=[packed[8*j+k] for j in keep for k in range(8)]
    columns=("packed_grid","geometry","local","winner","prior","weight","loser")
    types=(np.uint8,np.int16,np.float32,np.int32,np.float32,np.float32,np.int32)
    path=OUT/"native-states.npz"
    save(path,{k:np.asarray(v,dtype=t) for k,v,t in zip(columns,zip(*packed,strict=True),types,strict=True)})
    counts=Counter("helpful" if p["helpful"] else "protective" for p in parents)
    assert len({p["task"] for p in parents})==len(parents) and counts["helpful"]>=50 and counts["protective"]>=25
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),parents=parents,
                    file=digest(path),native_orientations=len(packed),physically_confirmed_tapes=2*len(packed),removed=removed,counts=counts))
    print("Frozen39 physically reachable choices",dict(counts),dict(removed),len(packed),flush=True)


if __name__=="__main__": main()
