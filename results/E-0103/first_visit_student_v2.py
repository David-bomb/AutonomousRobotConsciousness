"""Обучать одну сеть выходу из повторяющегося наблюдения при первом предъявлении."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import consensus_student as teacher
import elite_initializer as original
from first_visit_exit import OUT as FORKS
from frontier_data import FOLDER
from leader_frontier import ACTOR
from own_grpo_transfer import transfer
from policy_impl import SIDE, encode
from protocol import HERE, SEED, course, digest, read
from review_revision import revised
from rollout_values import replay_prefix

OUT=HERE/"first-visit-student"
ARMS=("prior","exit")
STEPS=(32,128,512,2048)
ONLINE=(4096,16384,65536,131072)


def register():
    assert read(FORKS/"result.json")["eligible"]
    spec=dict(driver=digest(Path(__file__)),forks=digest(FORKS/"result.json"),general=digest(teacher.OUT/"data.json"),
              donor=digest(ACTOR/"weights.pt"),seed=SEED,device="cuda",warm=True,steps=STEPS,online=ONLINE,
              base=digest(HERE/"consensus_student.py"),transfer=digest(HERE/"own_grpo_transfer.py"),
              design="Same 48 observed successful moves from the original 500 maps, 24 ordinary one-view teacher distributions from all 960 native train starts, 24 first-occurrence decisions where the frozen teacher loses but at least one alternative first physical command finishes with its usual greedy continuation. Both branches use identical one-view input and sample indices. At correction points the control matches the teacher prior; treatment conditions the prior on actually winning commands, multiplying by their observed terminal returns before normalization. Conditional labels use only the native orientation with a certified physical continuation. No visit count, mask or test-time search. Same reward-weighted cross entropy, Adam .0001, T=.25 and frozen online28 start. Rank on native40/d32/d16/earlier budget, pass both into standard G4 GRPO.")
    spec["first_registration"]=digest(OUT/"registration.json")
    spec["amendment"]="The original preflight used stored integer 0/1 as NumPy indices. Cast them to a Boolean mask when checking support. The training targets already used the Boolean positive-return mask. No weights were trained beforehand."
    return revised(OUT/"registration-v2.json",OUT/"registration-v3.json",spec,"driver","base")


def load():
    src=read(FORKS/"result.json")
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    data,targets,tables=teacher.load()
    prior=targets["single"].numpy()
    width=len(data["action"])
    grids,geos,locals_,priors,corrected=[],[],[],[],[]
    families={}
    ids=[]
    for tid,sha in sorted(src["cases"].items()):
        path=FORKS/"cases"/(tid+".json")
        if digest(path)!=sha:
            raise ValueError(f"Changed training case {tid}")
        r=read(path)
        returns=np.array([v["actual_return"] for v in r["rides"]],dtype=np.float64)
        if returns[r["greedy"]]>0 or not returns.any(): continue
        row=tasks[tid]
        env=course.CourseRide(row)
        replay_prefix(env,r["prefix"])
        cells,geo,local=encode(env.view())
        actions=np.array(r["old"],dtype=np.float64)
        p=np.exp(actions-actions.max())
        p/=p.sum()
        won=returns>0
        q=np.zeros(8,np.float64)
        q[won]=np.exp(actions[won]-actions[won].max())*returns[won]
        q/=q.sum()
        grid=np.zeros((SIDE,SIDE),np.uint8)
        grid[:cells.shape[0],:cells.shape[1]]=cells
        families.setdefault(row["family"],[]).append(len(ids))
        ids.append(tid)
        grids.append(grid)
        geos.append(geo)
        locals_.append(local)
        priors.append(p)
        corrected.append(q)
    assert len(ids)==sum(v["single_rescue"] for v in src["stats"].values())
    for k,extra in (("grids",grids),("geometry",geos),("local",locals_)):
        data[k]=teacher.Joined(data[k],np.asarray(extra),width)
    data["action"]=np.r_[data["action"],len(prior)+np.arange(len(ids),dtype=np.int32)]
    data["reward"]=np.r_[data["reward"],np.ones(len(ids),np.float32)]
    alternatives={a:torch.from_numpy(np.concatenate((prior,np.asarray(v,dtype=np.float32)))) for a,v in zip(ARMS,(priors,corrected),strict=True)}
    tables.update(first_visit_offset=width,first_visit_families=[v for k,v in sorted(families.items())])
    return data,alternatives,tables,ids


def draw(rng,tables,unused):
    ids=teacher.draw(rng,tables,None)
    options=tables["first_visit_families"]
    kinds=rng.integers(len(options),size=24)
    for i,parents in enumerate(options):
        where=np.flatnonzero(kinds==i)
        ids[72+where]=tables["first_visit_offset"]+rng.choice(parents,len(where))
    return ids


def check():
    spec=register()
    data,targets,tables,ids=load()
    index=tables["first_visit_offset"]
    for i,tid in enumerate(ids):
        pt=read(FORKS/"cases"/(tid+".json"))
        q=targets["exit"][data["action"][index+i]].numpy()
        p=targets["prior"][data["action"][index+i]].numpy()
        success=np.asarray([r["success"] for r in pt["rides"]],dtype=bool)
        assert int(p.argmax())==pt["greedy"] and q[pt["greedy"]]==0 and q[~success].sum()==0
        assert np.isclose(q[success].sum(),1.) and np.isclose(p.sum(),1.)
    rng=np.random.default_rng(SEED)
    for _ in range(250):
        sample=draw(rng,tables,None)
        assert np.all(sample[:48]<tables["size"]) and np.all(sample[48:72]>=tables["size"])
        assert np.all(sample[48:72]<index) and np.all(sample[72:]>=index)
        a=data["action"][sample]
        assert torch.equal(targets["prior"][a[:72]],targets["exit"][a[:72]])
        assert not torch.equal(targets["prior"][a[72:]],targets["exit"][a[72:]])
    course.register(OUT/"check-v3.json",dict(driver=spec["driver"],cases=len(ids),independent_physical_cases=digest(FORKS/"result.json"),
                                         matched_batches=250,gradient=digest(teacher.OUT/"check-v2.json")))
    print("Physical training alternatives",len(ids),flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    assert (teacher.OUT/"complete.json").exists() and torch.cuda.is_available()
    spec=register()
    assert read(OUT/"check-v3.json")["driver"]==spec["driver"]
    data,targets,tables,_=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for b in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,common=digest(OUT/"registration-v3.json")))
            table=targets[arm].cuda()
            def loss(logits,ids,weight):
                return teacher.cross_entropy(logits,table[ids],weight)
            with patch.object(original,"OUT",dest),patch.object(original,"PARENT",ACTOR),patch.object(original,"draw",draw),patch.object(original,"objective",loss):
                p=original.train("warm",b,data,tables,None,held)
            points.append(dict(arm=arm,step=b,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                               **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,targets,table
    nominees={a:max((p for p in points if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    results={}
    for arm,p in nominees.items():
        results[arm]=transfer("first-visit-"+arm,OUT/arm/"models/warm"/str(p["step"]),ONLINE)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration-v3.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
