"""Сравнить сохранение и передачу выигравшей команды во втором поколении учителей."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import elite_budget_checkpoint as trainer
import paired_orientation_student as rotation
import paired_policy_student as paired
from frontier_data import FOLDER
from orientation37_transfer import PARENT
from own_grpo_transfer import transfer
from protocol import HERE,SEED,course,digest,read
from repeated_ride_training import PackedGrids
from second_policy_decisions import OUT as BANK

OUT=HERE/"second-policy-student"
ARMS=("native","retain","oriented")
STEPS=(64,128,512,2048)
ONLINE=(4096,16384,65536,131072)


def register():
    d=read(BANK/"data.json")
    assert d["training_eligible"]
    spec=dict(driver=digest(Path(__file__)),bank=digest(BANK/"data.json"),source=digest(PARENT/"weights.pt"),
              trainer=digest(Path(trainer.__file__)),checkpoint=digest(HERE/"first-visit-student/checkpoint-check.json"),
              sampler=digest(Path(rotation.__file__)),early_curve=digest(HERE/"orientation-learning-curve/result.json"),
              seed=SEED,device="cuda",prep=STEPS,online=ONLINE,
              design="From preparatory dev37 compare: winning blind teacher action in native orientation, current dev37 "
              "probabilities in the sampled physical orientation, winning physical action in the SAME sampled orientation. "
              "All use the same source37, 48 true own native-success examples, 24 ordinary public anchors from source37, "
              "12 actual disagreement states won by the complementary teacher, 12 won by source37, common return weight, "
              "CE/T=.25 and fresh Adam .0001. No planner, winner identifier or orientation ensemble at evaluation. "
              "Both short budgets are fully checkpointed. Per arm nominate by held40/d32/d16/earliest. Also nominate the "
              "single best preparation across all arms by allowed dev, stage then earlier step. Transfer distinct choices "
              "to identical ordinary G4x16 online GRPO with fresh Adam .000025. Report the two selection rules separately. "
              "When a new online result exceeds 37, independently repeat that transfer seed+1 through the relevant budget.")
    course.register(OUT/"registration.json",spec)
    return spec


def load():
    with patch.object(paired,"OUT",BANK):
        base,original,opts,lookup=paired.load()
    offset=len(base["action"])
    where=np.full(len(lookup),-1,dtype=np.int32)
    blocks={}
    total=index=0
    for m in read(BANK/"data.json")["shards"]:
        tid=m["task"]
        meta=read(BANK/"shards"/(tid+".json"))
        decisions=[i for i,t in enumerate(meta["tags"],index) if t["kind"]=="decision"]
        assert all(tid==j for j,t in lookup[index:index+m["states"]])
        index+=m["states"]
        if not decisions: continue
        path=BANK/"oriented"/(tid+".npz")
        n=8*len(decisions)
        assert n==meta["variants"] and digest(path)==meta["oriented"]
        where[decisions]=offset+total+np.arange(0,n,8)
        with np.load(path,allow_pickle=False) as arrays:
            for k in arrays.files: blocks.setdefault(k,[]).append(arrays[k])
        total+=n
    assert index==len(lookup)
    extra={k:np.concatenate(v) for k,v in blocks.items()}
    extra["grids"]=PackedGrids(extra.pop("packed_grid"))
    assert total==len(extra["action"])==read(BANK/"data.json")["counts"]["oriented"]
    targets={}
    orig=original["hard"]
    hard=np.eye(8,dtype=np.float32)[extra["action"]]
    for label,values in (("retain",extra["prior"]),("winning",hard)):
        targets[label]=torch.cat((orig,torch.from_numpy(values)),dim=0)
    data={k:paired.Joined(base[k],extra[k],offset) for k in ("geometry","local","grids")}
    data["action"]=np.r_[base["action"],len(orig)+np.arange(total,dtype=np.int32)]
    data["reward"]=np.r_[base["reward"],extra["weight"]]
    return data,targets,(opts,where),base,original


def check():
    spec=register()
    data,target,options,base,original=load()
    opts,where=options
    keys=np.nonzero(where>=0)[0]
    raw=opts[2]+keys
    moved=where[keys]
    for s in range(0,len(keys),100):
        a,b=raw[s:s+100],moved[s:s+100]
        for field in ("grids","geometry","local","reward"): assert np.array_equal(data[field][b],base[field][a])
        ia,ib=base["action"][a],data["action"][b]
        assert torch.equal(original["hard"][ia],target["winning"][ib])
        assert torch.allclose(original["prior"][ia],target["retain"][ib],atol=2e-6,rtol=2e-5)
    gs=[np.random.default_rng(SEED) for _ in ARMS]
    examples=0
    for _ in range(500):
        a=rotation.draw(gs[0],options,None,override=np.zeros(24,dtype=np.int64))
        b=rotation.draw(gs[1],options,None)
        c=rotation.draw(gs[2],options,None)
        assert np.array_equal(b,c) and np.array_equal(a[:72],b[:72]) and np.array_equal(data["reward"][a],data["reward"][b])
        delta=(b-a)[72:]
        assert delta.min()>=0 and delta.max()<8
        assert torch.equal(target["winning"][data["action"][a[:72]]],target["retain"][data["action"][b[:72]]])
        examples+=np.count_nonzero(delta)
    course.register(OUT/"check.json",dict(code=spec["driver"],native_rows=len(keys),matched_batches=500,rotated_draws=int(examples),
                    physically_replayed=read(BANK/"data.json")["counts"]["oriented"]))
    print("Second-generation matched targets checked",len(keys),int(examples),flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert read(OUT/"check.json")["code"]==spec["driver"] and torch.cuda.is_available()
    data,targets,options,_,_=load()
    held=read(FOLDER/"probe.json")
    points=[]
    zeros=np.zeros(24,dtype=np.int64)
    for b in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,common=digest(OUT/"registration.json"),data=digest(BANK/"data.json")))
            table=targets["retain" if arm=="retain" else "winning"].cuda()
            def loss(q,idx,weight): return paired.cross_entropy(q,table[idx],weight)
            def draw(rng,opts,unused): return rotation.draw(rng,opts,None,override=zeros if arm=="native" else None)
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",PARENT),patch.object(trainer,"draw",draw),patch.object(trainer,"objective",loss):
                p=trainer.train("warm",b,data,options,None,held)
            points.append(dict(arm=arm,step=b,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                               **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,targets,table
    nominations={"held-"+a:max((p for p in points if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    nominations["dev"]=max(points,key=lambda p:(p["dev"],p["stage"],-p["step"]))
    course.register(OUT/"nominations.json",dict(points=points,choices=nominations))
    runs={}
    outcomes={}
    def run(p,budgets,seed):
        return transfer(f"two-generation-{p['arm']}-{p['step']}",OUT/p["arm"]/"models/warm"/str(p["step"]),budgets,seed)
    for label,p in nominations.items():
        if p["weights"] not in runs: runs[p["weights"]]=run(p,ONLINE,SEED)
        if (HERE/"verified-target.json").exists(): return
        outcomes[label]=runs[p["weights"]]
    label,best=max(((k,pt) for k,rs in outcomes.items() for pt in rs),key=lambda kv:(kv[1]["dev"],kv[1]["stage"],-kv[1]["budget"]))
    repeat=None
    if best["dev"]>37:
        repeat=run(nominations[label],[b for b in ONLINE if b<=best["budget"]],SEED+1)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes,seed_repeat=repeat))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
