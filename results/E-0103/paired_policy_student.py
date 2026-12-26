"""Передать одной Navigator решения двух политик, отобранные по фактическому исходу."""
from collections import defaultdict
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch

from archive_achieved_peak import PARENT
from consensus_student import Joined, cross_entropy
import elite_initializer as original
from frontier_data import FOLDER
from own_grpo_transfer import transfer
from paired_policy_data import OUT, OLD, NEW
from policy_impl import encode
from protocol import HERE, SEED, course, digest, read
from repeated_ride_training import PackedGrids

ARMS=("prior","chosen","hard")
STEPS=(32,128,512,2048)
ONLINE=(4096,16384,65536,131072)
base_draw=original.draw


def register():
    spec=dict(driver=digest(Path(__file__)),collected=digest(OUT/"data-registration.json"),donor=digest(PARENT/"weights.pt"),
              native=digest(original.OUT/"data.json"),preparer=digest(HERE/"elite_initializer.py"),transfer=digest(HERE/"own_grpo_transfer.py"),
              seed=SEED,device="cuda",steps=STEPS,online=ONLINE,arms=ARMS,
              design="Start all three students from independently replayed online34, fresh Adam .0001, T=.25. Matched 96-example batches: 48 original return-weighted successes on the fixed 428-map bank; 24 unchanged teacher34 soft labels on native states of its own greedy occupancy; 12 certified disagreement states where the older actor's full suffix won, and 12 where the newer actor's won. Sample family, parent and recorded state uniformly within each stratum. On disagreement states use the unchanged 34 prior, successful teacher distribution, or successful teacher's one-hot greedy action in the respective arms, with the observed positive return as common weight. One shared cross-entropy objective and identical input tensors for all three. No teacher lookup, family id or switch at inference.",
              transfer_rule="Per arm rank by held native40, d32, d16, lower budget and transfer all nominees to actual online G4/16-start GRPO. Count preparation and new native optimizer interactions separately.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def load():
    raw,nf,nb=original.load()
    width=len(raw["action"])
    meta=read(OUT/"data.json")
    parents={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    parts=defaultdict(list)
    by=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    lookup=[]
    for entry in meta["shards"]:
        tid=entry["task"]
        path=OUT/"shards"/(tid+".npz")
        receipt=path.with_suffix(".json")
        assert digest(path)==entry["sha"] and digest(receipt)==entry["receipt"]
        tags=read(receipt)["tags"]
        with np.load(path,allow_pickle=False) as shard:
            assert len(shard["weight"])==len(tags)==entry["states"]
            for k in shard.files: parts[k].append(shard[k])
        for t in tags:
            k="anchor" if t["kind"]=="anchor" else t["winner"]
            by[k][parents[tid]][tid].append(len(lookup))
            lookup.append((tid,t))
    cols={k:np.concatenate(v) for k,v in parts.items()}
    cols["grids"]=PackedGrids(cols.pop("packed_grid"))
    data={k:Joined(raw[k],cols[k],width) for k in ("geometry","local","grids")}
    n=len(lookup)
    data["action"]=np.r_[raw["action"].astype(np.int32),8+np.arange(n,dtype=np.int32)]
    data["reward"]=np.r_[raw["reward"],cols["weight"]]
    eye=np.eye(8,dtype=np.float32)
    goals={a:torch.from_numpy(np.concatenate((eye,cols[a]))) for a in ARMS}
    strata={k:[[rows[t] for t in sorted(rows)] for _,rows in sorted(families.items())] for k,families in by.items()}
    return data,goals,(nf,nb,width,strata),lookup


def draw(rng,options,unused):
    nf,nb,width,strata=options
    v=base_draw(rng,nf,nb)
    i=48
    for kind,n in (("anchor",24),("old",12),("new",12)):
        buckets=strata[kind]
        for j in rng.integers(len(buckets),size=n):
            parents=buckets[j]
            states=parents[rng.integers(len(parents))]
            v[i]=width+states[rng.integers(len(states))]
            i+=1
    return v


def check():
    spec=register()
    data,goals,opts,lookup=load()
    width=opts[2]
    rng=np.random.default_rng(SEED)
    for _ in range(250):
        ids=draw(rng,opts,None)
        assert np.all(ids[:48]<width)
        tags=[lookup[i-width][1] for i in ids[48:]]
        assert all(t["kind"]=="anchor" for t in tags[:24])
        assert all(t["kind"]=="decision" and t["winner"]=="old" for t in tags[24:36])
        assert all(t["kind"]=="decision" and t["winner"]=="new" for t in tags[36:])
        a=data["action"][ids]
        assert torch.equal(goals["prior"][a[:72]],goals["chosen"][a[:72]]) and torch.equal(goals["prior"][a[:72]],goals["hard"][a[:72]])
        assert np.allclose(goals["chosen"][a].sum(1).numpy(),1) and np.allclose(goals["hard"][a].sum(1).numpy(),1)
        assert torch.equal(goals["chosen"][a[72:]].argmax(1),goals["hard"][a[72:]].argmax(1))
        assert torch.all(goals["chosen"][a[72:84]].argmax(1)!=goals["prior"][a[72:84]].argmax(1))
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    for i in random.Random("E103-suffix-data-qa").sample(range(len(lookup)),128):
        tid,t=lookup[i]
        root=OLD/"calibration" if t["source"]=="old" else NEW/"cases"
        tape=read(root/(tid+".json"))["greedy"]["commands"]
        env=course.CourseRide(rows[tid])
        for a in tape[:t["step"]]: assert not env.step(int(a))[1]
        cells,geo,vec=encode(env.view())
        j=np.array([width+i])
        actual=data["grids"][j][0]
        h,w=cells.shape
        assert np.array_equal(cells,actual[:h,:w]) and not actual[h:].any() and not actual[:h,w:].any()
        assert np.array_equal(geo,data["geometry"][j][0]) and np.array_equal(vec,data["local"][j][0])
        assert abs(float(data["reward"][j][0])-t["reward"])<1e-7
    course.register(OUT/"check.json",dict(driver=spec["driver"],data=digest(OUT/"data.json"),physical=128,batches=250,
                                         shared_objective=digest(HERE/"consensus-student/check.json")))
    print("Paired teacher student checks",len(lookup),128,250,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    assert torch.cuda.is_available()
    spec=register()
    assert read(OUT/"check.json")["driver"]==spec["driver"]
    data,goals,opts,_=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for b in STEPS:
        for a in ARMS:
            dest=OUT/a
            course.register(dest/"registration.json",dict(arm=a,common=digest(OUT/"training-registration.json"),data=digest(OUT/"data.json")))
            table=goals[a].cuda()
            def loss(logits,ids,weight): return cross_entropy(logits,table[ids],weight)
            with patch.object(original,"OUT",dest),patch.object(original,"PARENT",PARENT),patch.object(original,"draw",draw),patch.object(original,"objective",loss):
                r=original.train("warm",b,data,opts,None,held)
            points.append(dict(arm=a,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,goals,table
    nominees={a:max((v for v in points if v["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    results={}
    for a,r in nominees.items():
        results[a]=transfer("suffix-policy-"+a,OUT/a/"models/warm"/str(r["step"]),ONLINE)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    elif sys.argv[1:]==["--check"]: check()
    else: main()
