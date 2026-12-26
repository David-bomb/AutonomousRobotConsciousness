"""Подготовить одну сеть на собственных исправимых решениях непосредственно со старта A."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import elite_budget_checkpoint as trainer
import leader39_retention as fresh
import paired_policy_student as paired
import side_passage_student as base
from early_family39 import LEADER
from frontier_data import FOLDER
from leader39_choice_pack import OUT
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read

ARMS=("prior-native","prior-rotated","margin-native","margin-rotated","hard-rotated")
ONLINE=(1024,4096,16384,65536,131072)


def register():
    d=read(OUT/"data.json")
    spec=dict(code=digest(Path(__file__)),data=digest(OUT/"data.json"),source=digest(LEADER/"weights.pt"),
              controls=digest(fresh.OUT/"generation1/target-check.json"),trainer=digest(Path(trainer.__file__)),
              seed=SEED,device="cuda",prep=base.STEPS,online=ONLINE,counts=d["counts"],design=
              "From authenticated frozen online39 all preparations receive identical first 48 actual winning native "
              "commands and 24 original training occupancy anchors with probabilities refreshed at 39. The last 24 "
              "inputs sample 16 helpful and eight protective original free-route choices of THIS SAME actor, balanced "
              "by family and parent. Compare 2x2 prior vs a limited winner logit increase, native vs eight physically "
              "confirmed orientations. Add an exact one-hot winner control on the eight orientations. For the limited "
              "target increase ONLY the observed winning logit until its odds are at least 1.25 times the largest "
              "other action; if already above the margin preserve all probabilities exactly. Preserve every other "
              "pair of actions' odds ratios. Post-normalization the physically winning action is the greedy argmax. "
              "All arms use one actual-return weighted CE, T=.25, fresh Adam .0001. At 16/64/128/512/2048 updates "
              "freeze one policy, then nominate each arm by held native40/d32/d16/earlier plus best by allowed "
              "dev/stage/earlier. Continue distinct nominees and the unprepared 39 reference in the same standard "
              "G4x16 GRPO through 1024/4096/16384. Continue best prior and best corrected nominee by dev/stage/early "
              "to 65536/131072 alongside direct. Repeat both best corrected and direct on seed+1 up to peak budget "
              "if corrected exceeds 39 AND direct at matched budget. The direct branch is shared with the earlier "
              "registered retention study at the same freeze boundaries. No sampler, action override or stochastic "
              "draw in any assessment.")
    course.register(OUT/"registration.json",spec)
    return spec


def load():
    with patch.object(base,"OUT",OUT):
        data,tables,opts,extra=base.load()
    ids,n=fresh.active_indices(data,opts)
    anchors=data["action"][ids[:n]]
    target_file=fresh.OUT/"generation1/soft-targets.npz"
    proof=read(fresh.OUT/"generation1/target-check.json")
    assert digest(target_file)==proof["table"] and proof["source"]==digest(LEADER/"weights.pt")
    with np.load(target_file,allow_pickle=False) as pack:
        assert np.array_equal(pack["pos"][:n],anchors)
        anchors39=torch.from_numpy(pack["fresh"][:n].copy())
    for tab in tables.values(): tab[anchors]=anchors39
    probs=extra["prior"]
    winners=extra["winner"]
    idx=np.arange(len(winners))
    rest=probs.astype(np.float64)
    rest[idx,winners]=0.
    peak=rest.max(1)
    old=probs[idx,winners].astype(np.float64)
    top=np.maximum(old,1.25*peak)
    changed=top>old
    adjusted=probs.copy()
    modified=probs[changed].astype(np.float64)
    modified[np.arange(changed.sum()),winners[changed]]=top[changed]
    adjusted[changed]=modified/modified.sum(1,keepdims=True)
    margin=tables["prior"].clone()
    margin[-len(winners):]=torch.from_numpy(adjusted)
    return data,{"prior":tables["prior"],"margin":margin,"hard":tables["hard"]},opts,extra


def draw(rng,opts,rotated):
    indices=base.draw(rng,opts,None)
    if not rotated:
        offset=opts[1]
        indices[72:]-=(indices[72:]-offset)%8
    return indices


def check():
    spec=register()
    data,tables,opts,extra=load()
    w,lo=extra["winner"],extra["loser"]
    p,q=(tables[k][-len(w):].numpy() for k in ("prior","margin"))
    idx=np.arange(len(w))
    mask=np.ones_like(p,dtype=bool)
    mask[idx,w]=False
    old_others=p[mask].reshape(-1,7)
    new_others=q[mask].reshape(-1,7)
    satisfy=p[idx,w]>=1.25*old_others.max(1)
    assert np.array_equal(q[satisfy],p[satisfy]) and np.all(q.argmax(1)==w)
    assert np.all(q[idx,w]+1e-6>=1.25*new_others.max(1)) and np.allclose(q.sum(1),1.,atol=2e-6)
    assert np.allclose(new_others*old_others.sum(1,keepdims=True),old_others*new_others.sum(1,keepdims=True),atol=1e-7)
    r,s=np.random.default_rng(SEED),np.random.default_rng(SEED)
    parents=read(OUT/"data.json")["parents"]
    for _ in range(500):
        a,b=draw(r,opts,False),draw(s,opts,True)
        assert np.array_equal(a[:72],b[:72]) and np.all((a[72:]-opts[1])%8==0)
        ia=(a[72:]-opts[1])//8
        assert np.array_equal(ia,(b[72:]-opts[1])//8)
        assert [parents[j]["helpful"] for j in ia]==[True]*16+[False]*8
        acts=data["action"][a[:72]]
        assert all(torch.equal(tables["prior"][acts],v[acts]) for v in tables.values())
    help_native=np.array([p["helpful"] for p in parents])
    assert np.array_equal(p[::8].argmax(1),np.where(help_native,lo[::8],w[::8]))
    course.register(OUT/"check.json",dict(code=spec["code"],matched_draws=500,rows=len(q),original=len(w)//8,
                    prior_winner_native=int((p[::8].argmax(1)==w[::8]).sum()),
                    prior_winner_augmented=int((p.argmax(1)==w).sum()),margin_winner_augmented=len(q),
                    all_other_odds_retained=True,unchanged_margin=int(satisfy.sum()),native_always_free_for_source39=True))
    print("Reachable 39 pair and odds checks",len(w)//8,len(w),int(satisfy.sum()),flush=True)


def main():
    spec=register()
    assert read(OUT/"check.json")["code"]==spec["code"] and torch.cuda.is_available()
    data,tables,opts,_=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for b in base.STEPS:
        for arm in ARMS:
            target,mode=arm.split("-")
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,common=digest(OUT/"registration.json")))
            table=tables[target].cuda()
            def sample(rng,options,unused): return draw(rng,options,mode=="rotated")
            def loss(q,idx,weight): return paired.cross_entropy(q,table[idx],weight)
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",LEADER),patch.object(trainer,"draw",sample),patch.object(trainer,"objective",loss):
                r=trainer.train("warm",b,data,opts,None,held)
            points.append(dict(arm=arm,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,tables,table
    nominated={a:max((p for p in points if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    nominated["dev"]=max(points,key=lambda p:(p["dev"],p["stage"],-p["step"]))
    course.register(OUT/"nominations.json",dict(points=points,choices=nominated))
    refs={"direct":("retention39-g1-direct",LEADER)}
    for p in nominated.values():
        name=p["arm"]+"-"+str(p["step"])
        refs[name]=("own-choice39-"+name,OUT/p["arm"]/"models/warm"/str(p["step"]))
    outcomes={}
    def run(name,b,seed=SEED):
        if (HERE/"verified-target.json").exists(): return True
        key=(name,b,seed)
        if key not in outcomes:
            origin,folder=refs[name]
            row=transfer(origin,folder,[b],seed)[0]
            outcomes[key]=dict(name=name,seed=seed,folder=f"runs/grpo-g4-{origin}-s{seed}-elite-transfer/{b}",**row)
        return (HERE/"verified-target.json").exists()
    for b in ONLINE[:3]:
        for name in refs:
            if run(name,b): return
    rank=lambda q:(q["dev"],q["stage"],-q["budget"])
    winners=[]
    for prior in (True,False):
        best=max((r for r in outcomes.values() if r["name"]!="direct" and r["name"].startswith("prior-")==prior),key=rank)
        winners.append(best["name"])
    for b in ONLINE[3:]:
        for name in ("direct",*winners):
            if run(name,b): return
    qualified=[r for r in outcomes.values() if r["name"]!="direct" and not r["name"].startswith("prior-") and
               r["dev"]>max(39,outcomes["direct",r["budget"],SEED]["dev"])]
    if qualified:
        peak=max(qualified,key=rank)
        for b in ONLINE:
            for name in (peak["name"],"direct"):
                if run(name,b,SEED+1): return
            if b==peak["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),
                    nomination=digest(OUT/"nominations.json"),outcomes=list(outcomes.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
