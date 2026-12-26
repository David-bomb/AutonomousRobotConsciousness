"""Подготовить одну сеть на решениях, физически проверенных в исходном лабиринте."""
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import elite_budget_checkpoint as trainer
import paired_policy_student as paired
from frontier_data import FOLDER
from orientation37_transfer import PARENT
from own_grpo_transfer import transfer
from protocol import HERE,SEED,course,digest,read
from repeated_ride_training import PackedGrids
from rotation_probe import transformed,action_map
from second_policy_decisions import OUT as ANCHORS, orientations, save
from side_passage_native_decisions import OUT as SOURCE
from train_policy_drift import network

OUT=HERE/"side-passage-student"
ARMS=("prior","pair","hard")
STEPS=(16,64,128,512,2048)
ONLINE=(4096,16384,65536,131072)


def register():
    d=read(SOURCE/"result.json")
    assert d["eligible"] and d["stats"]["all"]["maps"]==len(d["cases"])==771
    spec=dict(driver=digest(Path(__file__)),measurements=digest(SOURCE/"result.json"),train=digest(FOLDER/"train.json"),
              source=digest(PARENT/"weights.pt"),anchors=digest(ANCHORS/"data.json"),trainer=digest(Path(trainer.__file__)),
              old_sampler=digest(Path(paired.__file__)),augmentation=digest(HERE/"second_policy_decisions.py"),
              seed=SEED,device="cuda",prep=STEPS,online=ONLINE,batch=96,temperature=.25,learning_rate=.0001,
              design="Same frozen 37 start, fresh Adam, 48 real winning native moves and 24 original public occupancy "
              "anchors kept identical to the existing second-generation student. Final 24 samples use 16 helpful and "
              "eight protective original-map decisions; sample family first, then parent, then a physically verified "
              "orientation. No narrow or hybrid observations enter training. All three arms get the SAME native inputs, "
              "actual successful return weights, draws and one cross-entropy objective. Prior retains the frozen native "
              "action distribution. Pair moves just enough mass from the losing action to the winner for at least 75% "
              "of their joint mass while leaving the other six probabilities exactly intact. Hard uses the observed "
              "winning action only. Both winner and loser were physically observed on the native map with identical "
              "prefix; their sole changed command was followed by the same frozen greedy actor. At exact budgets "
              "16/64/128/512/2048, profile native40, d32, d16, stage100 and dev100. Nominate each arm by held40/d32/d16/"
              "earliest and separately the strongest preparation by allowed dev/stage/earliest. Continue all distinct "
              "nominees in regular native online G4 x16 GRPO. Repeat a new online peak above 37 on seed+1. Single "
              "unmodified blind Navigator on all ordinary evaluations.")
    course.register(OUT/"registration.json",spec)
    return spec


def prepare():
    torch.set_num_threads(1)
    spec=register()
    d=read(SOURCE/"result.json")
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    net=network(PARENT/"weights.pt")
    blocks=[]
    parents=[]
    for tid,sha in sorted(d["cases"].items()):
        src=SOURCE/"cases"/(tid+".json")
        assert digest(src)==sha
        c=read(src)
        if c.get("collision") or c["counterfactual"] is None:
            continue
        orig,alternate=c["original"],c["counterfactual"]
        if orig["success"]==alternate["success"]:
            continue
        helpful=bool(alternate["success"])
        winner,loser=(alternate,orig) if helpful else (orig,alternate)
        i=c["step"]
        assert winner["commands"][:i]==loser["commands"][:i] and winner["commands"][i]!=loser["commands"][i]
        a,b=int(winner["commands"][i]),int(loser["commands"][i])
        target=dict(step=i,cmd=a,reward=winner["actual_return"])
        positives=orientations(tasks[tid],target,winner,net)
        for j,r in enumerate(positives):
            mirror,turns=divmod(j,4)
            moves=action_map(turns,bool(mirror))
            env=course.CourseRide(transformed(tasks[tid],turns,bool(mirror)))
            for h,cmd in enumerate(loser["commands"],1):
                assert env.step(moves[int(cmd)])[1]==(h==loser["steps"])
            verified=env.record()
            assert all(verified[k]==loser[k] for k in ("success","status","shortest","steps","refuels","repairs","bumps"))
            assert r[3]==moves[a] and moves[b]!=moves[a]
            blocks.append((*r,moves[b]))
        parents.append(dict(task=tid,family=tasks[tid]["family"],helpful=helpful,step=i))
    assert len(parents)==82 and sum(p["helpful"] for p in parents)==70 and len(blocks)==8*len(parents)
    cols=("packed_grid","geometry","local","winner","prior","weight","loser")
    types=(np.uint8,np.int16,np.float32,np.int32,np.float32,np.float32,np.int32)
    dest=OUT/"native-states.npz"
    save(dest,{k:np.asarray(v,dtype=t) for k,v,t in zip(cols,zip(*blocks,strict=True),types,strict=True)})
    course.register(OUT/"data.json",dict(registration=digest(OUT/"registration.json"),driver=spec["driver"],parents=parents,
                    file=digest(dest),native_orientations=len(blocks),physically_confirmed_tapes=2*len(blocks)))


def load():
    meta=read(OUT/"data.json")
    p=OUT/"native-states.npz"
    assert digest(p)==meta["file"]
    with np.load(p,allow_pickle=False) as pack:
        extra={k:pack[k] for k in pack.files}
    extra["grids"]=PackedGrids(extra["packed_grid"])
    with patch.object(paired,"OUT",ANCHORS):
        base,prior,options,_=paired.load()
    offset=len(base["action"])
    original=prior["hard"]
    data={k:paired.Joined(base[k],extra[k],offset) for k in ("grids","geometry","local")}
    count=len(extra["winner"])
    data["action"]=np.r_[base["action"],len(original)+np.arange(count,dtype=np.int32)]
    data["reward"]=np.r_[base["reward"],extra["weight"]]
    keep=extra["prior"]
    lo,hi=extra["loser"],extra["winner"]
    row=np.arange(count)
    mass=keep[row,lo]+keep[row,hi]
    shift=np.maximum(.75*mass-keep[row,hi],0.)
    pair=keep.copy()
    pair[row,hi]+=shift
    pair[row,lo]-=shift
    hard=np.eye(8,dtype=np.float32)[hi]
    sets={k:torch.cat((original,torch.from_numpy(v))) for k,v in zip(ARMS,(keep,pair,hard),strict=True)}
    by={True:defaultdict(list),False:defaultdict(list)}
    for i,r in enumerate(meta["parents"]):
        by[r["helpful"]][r["family"]].append(i)
    strata=[[d[k] for k in sorted(d)] for d in (by[True],by[False])]
    return data,sets,(options,offset,strata),extra


def draw(rng,options,unused):
    base,offset,strata=options
    indices=paired.draw(rng,base,None)
    aux=np.random.Generator(rng.bit_generator.jumped())
    keep=72
    for groups,n in zip(strata,(16,8),strict=True):
        for fam in aux.integers(len(groups),size=n):
            ids=groups[fam]
            parent=ids[aux.integers(len(ids))]
            indices[keep]=offset+8*parent+aux.integers(8)
            keep+=1
    return indices


def check():
    spec=register()
    data,tables,opts,extra=load()
    count=len(extra["winner"])
    probs={k:table[-count:].numpy() for k,table in tables.items()}
    a,b=extra["winner"],extra["loser"]
    rows=np.arange(count)
    mask=np.ones((count,8),dtype=bool)
    mask[rows,a]=False
    mask[rows,b]=False
    assert np.array_equal(probs["prior"][mask],probs["pair"][mask])
    assert np.all(probs["pair"][rows,a]>=.75*(probs["prior"][rows,a]+probs["prior"][rows,b])-1e-7)
    assert np.array_equal(probs["hard"].argmax(1),a)
    assert all(v.min()>=-1e-8 and np.allclose(v.sum(1),1.,atol=2e-6) for v in probs.values())
    parents=read(OUT/"data.json")["parents"]
    rng,reference=[np.random.default_rng(SEED) for _ in range(2)]
    seen=set()
    for _ in range(500):
        batch=draw(rng,opts,None)
        old=paired.draw(reference,opts[0],None)
        assert rng.bit_generator.state==reference.bit_generator.state and np.array_equal(batch[:72],old[:72])
        ids=data["action"][batch[:72]]
        assert torch.equal(tables["prior"][ids],tables["hard"][ids])
        which,rot=np.divmod(batch[72:]-opts[1],8)
        assert [parents[j]["helpful"] for j in which]==[True]*16+[False]*8
        seen.update(zip(which.tolist(),rot.tolist()))
    assert len(seen)==count
    course.register(OUT/"check.json",dict(code=spec["driver"],matched_batches=500,orientations_seen=count,
                    unmodified_six_probabilities=True,physical_tapes=read(OUT/"data.json")["physically_confirmed_tapes"]))
    print("Matched native choice student",len(parents),count,"choices and paired losing tapes verified",flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    spec=register()
    assert read(OUT/"check.json")["code"]==spec["driver"] and torch.cuda.is_available()
    data,tables,options,_=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for b in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,data=digest(OUT/"data.json"),common=digest(OUT/"registration.json")))
            table=tables[arm].cuda()
            def loss(q,idx,weight):
                return paired.cross_entropy(q,table[idx],weight)
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",PARENT),patch.object(trainer,"draw",draw),patch.object(trainer,"objective",loss):
                r=trainer.train("warm",b,data,options,None,held)
            points.append(dict(arm=arm,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,tables,table
    nominated={"held-"+k:max((p for p in points if p["arm"]==k),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for k in ARMS}
    nominated["dev"]=max(points,key=lambda p:(p["dev"],p["stage"],-p["step"]))
    course.register(OUT/"nominations.json",dict(points=points,choices=nominated))
    known={}
    outcomes={}
    def online(p,budgets,seed):
        return transfer(f"side-choice-{p['arm']}-{p['step']}",OUT/p["arm"]/"models/warm"/str(p["step"]),budgets,seed)
    for tag,p in nominated.items():
        if p["weights"] not in known:
            known[p["weights"]]=online(p,ONLINE,SEED)
        if (HERE/"verified-target.json").exists():
            return
        outcomes[tag]=known[p["weights"]]
    tag,best=max(((tag,p) for tag,group in outcomes.items() for p in group),key=lambda item:(item[1]["dev"],item[1]["stage"],-item[1]["budget"]))
    repeat=None
    if best["dev"]>37:
        repeat=online(nominated[tag],[b for b in ONLINE if b<=best["budget"]],SEED+1)
        if (HERE/"verified-target.json").exists():
            return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes,seed_repeat=repeat))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--prepare"]:
        prepare()
        check()
    else:
        main()
