"""Подготовить слепые наблюдения из пар с противоположными реальными исходами после одного хода."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

from frontier_data import FOLDER
from full_native_release import OUT as BANK
from orientation37_transfer import PARENT
from policy_impl import encode
from protocol import HERE,course,digest,read
from rotation_probe import transformed,action_map
from second_policy_decisions import orientations,save
from train_policy_drift import network

OUT=HERE/"full-native-release-student"


def signature(view):
    cells,geo,vec=encode(view)
    return sha256(np.array(geo,dtype="<i2").tobytes()+cells.tobytes()+vec.astype("<f4").tobytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    d=read(BANK/"result.json")
    assert d["eligible"]
    spec=dict(code=digest(Path(__file__)),trace=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),
              source=digest(PARENT/"weights.pt"),design="Use only changes of terminal success between neighboring "
              "prefixes of complete native own witnesses, evaluated with the same unchanged greedy continuation. "
              "Before augmentation group by exact original ENCODED public observation, reject conflicting winning "
              "commands or a winner also seen losing there, deduplicate identical (input,winner,loser) retaining the "
              "earliest reachable occurrence by number of earlier non-greedy actions, then step and task ID. "
              "Physically replay both successful and failing FULL native tapes under all eight rotations/reflections, "
              "store only the public original-map decision and frozen-prior probabilities at that decision. Keep "
              "anonymous family, parent, earlier-deviation counts and step only as training-sampler metadata.")
    course.register(OUT/"data-registration.json",spec)
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    contexts=defaultdict(list)
    for tid,sha in sorted(d["files"].items()):
        file=BANK/"cases"/(tid+".json")
        assert digest(file)==sha
        rec=read(file)
        if not rec["forks"]:
            continue
        last=rec["changes"][-1]
        witness=rec["branches"][str(last)]["commands"]
        choices={x["step"]:x for x in rec["forks"]}
        env=course.CourseRide(rows[tid])
        for i,cmd in enumerate(witness):
            if i in choices:
                c=choices[i]
                contexts[signature(env.view())].append(dict(task=tid,**c))
            assert env.step(int(cmd))[1]==(i+1==len(witness))
    selected=[]
    removed=Counter()
    for key,group in sorted(contexts.items()):
        wins={str(c["winner"]) for c in group}
        losses={str(c["losing"]) for c in group}
        if len(wins)!=1 or wins & losses:
            removed["conflicting"]+=len(group)
            continue
        for lose in sorted(losses):
            same=[c for c in group if c["losing"]==lose]
            chosen=min(same,key=lambda c:(c["earlier_off_policy"],c["step"],c["task"]))
            selected.append(dict(key=key,**chosen))
            removed["duplicates"]+=len(same)-1
    selected.sort(key=lambda c:(c["task"],c["step"]))
    course.register(OUT/"labels.json",dict(labels=selected,removed=removed,source=digest(BANK/"result.json")))
    net=network(PARENT/"weights.pt")
    active=None
    packed=[]
    parents=[]
    for c in selected:
        if (HERE/"verified-target.json").exists():
            return
        tid=c["task"]
        if tid!=active:
            records=read(BANK/"cases"/(tid+".json"))["branches"]
            active=tid
        w,l=(records[str(c[k])] for k in (("after","before") if c["helpful"] else ("before","after")))
        i=c["step"]
        assert w["success"] and not l["success"] and w["commands"][:i]==l["commands"][:i]
        a,b=int(w["commands"][i]),int(l["commands"][i])
        assert (str(a),str(b))==(c["winner"],c["losing"])
        variants=orientations(rows[tid],dict(step=i,cmd=a,reward=w["actual_return"]),w,net)
        for j,v in enumerate(variants):
            mirror,turns=divmod(j,4)
            moves=action_map(turns,bool(mirror))
            env=course.CourseRide(transformed(rows[tid],turns,bool(mirror)))
            for h,cmd in enumerate(l["commands"],1):
                assert env.step(moves[int(cmd)])[1]==(h==l["steps"])
            actual=env.record()
            assert all(actual[k]==l[k] for k in ("success","status","shortest","steps","refuels","repairs","bumps"))
            assert v[3]==moves[a] and moves[b]!=moves[a]
            packed.append((*v,moves[b]))
        parents.append(dict(task=tid,family=rows[tid]["family"],helpful=c["helpful"],step=i,depth=c["earlier_off_policy"]))
    cols=("packed_grid","geometry","local","winner","prior","weight","loser")
    types=(np.uint8,np.int16,np.float32,np.int32,np.float32,np.float32,np.int32)
    dest=OUT/"native-states.npz"
    save(dest,{k:np.asarray(v,dtype=t) for k,v,t in zip(cols,zip(*packed,strict=True),types,strict=True)})
    counts=Counter()
    for p in parents:
        counts["helpful" if p["helpful"] else "protective"]+=1
        counts["depth0"]+=p["depth"]==0
        counts["depth1"]+=p["depth"]==1
        counts["depth2plus"]+=p["depth"]>=2
    assert len(parents)+sum(removed.values())==d["counts"]["all"]["helpful"]+d["counts"]["all"]["protective"]
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),parents=parents,
                    file=digest(dest),native_orientations=len(packed),physically_confirmed_tapes=2*len(packed),
                    distinct_maps=len({p["task"] for p in parents}),counts=counts,removed=removed))
    print("Native complete-route isolated decisions",len(parents),dict(counts),dict(removed),"tapes",2*len(packed),flush=True)


if __name__=="__main__":
    main()
