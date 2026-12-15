"""Сравнить размер банка развилок и порядок по числу отклонений до решения."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import random
from unittest.mock import patch
import numpy as np
import torch

import elite_budget_checkpoint as trainer
import paired_policy_student as paired
import side_passage_student as small_study
from frontier_data import FOLDER
from full_native_release_data import OUT
from orientation37_transfer import PARENT
from own_grpo_transfer import transfer
from protocol import HERE,SEED,course,digest,read

ARMS=("prior","small","full","ordered")
STEPS=(16,64,128,512,2048)
ONLINE=(1024,4096,16384,65536,131072)
CYCLE=128


def register():
    d=read(OUT/"data.json")
    spec=dict(driver=digest(Path(__file__)),data=digest(OUT/"data.json"),source=digest(PARENT/"weights.pt"),
              prior_study=digest(small_study.OUT/"registration.json"),base_loader=digest(Path(small_study.__file__)),
              trainer=digest(Path(trainer.__file__)),seed=SEED,device="cuda",prep=STEPS,online=ONLINE,cycle=CYCLE,
              design="Use the same dev37 donor, fresh Adam .0001, T=.25 and 96-example return-weighted CE batches as the "
              "82-width-decision comparison. Its best of pair and hard targets by held40/d32/d16/earlier step (pair "
              "on a tie) defines ONE treatment objective before any new fitting. All arms retain exactly the same 48 "
              "native own moves and 24 source37 anchors. Draw the final 16 helpful and eight protective decisions by "
              "family, native parent, context, orientation. Compare source prior on full bank, treatment on nested 70+12 "
              "individual contexts, treatment on entire bank, and treatment on the identical full bank ordered within "
              "each 128-update cycle by number of earlier non-greedy acts before the decision. Reorder ONLY within the "
              "same outcome sign and family: even per-batch family/sign counts match. At every complete cycle both "
              "full arms have exactly the same sample/return/orientation multiset. The small arm has one decision per "
              "selected parent per sign and uses the same family and orientation draws as full. Measure intermediate "
              "16/64 results as different exposure, 128/512/2048 as same full multiset. Choose each arm by held40/d32/"
              "d16/earliest and separately the best prep by allowed dev/stage/earliest. Compare distinct nominees in "
              "the same unmodified native G4 x16 GRPO from 1024 through 131072 actual requested commands. Repeat a "
              "new online peak >37 on seed+1. Single blind policy, no routes, oracle, family, source or depth as inputs.",
              counts=d["counts"],physical_checks=d["physically_confirmed_tapes"])
    course.register(OUT/"registration.json",spec)
    return spec


def draw_decks(meta):
    kinds={True:defaultdict(lambda:defaultdict(list)),False:defaultdict(lambda:defaultdict(list))}
    for i,r in enumerate(meta):
        kinds[r["helpful"]][r["family"]][r["task"]].append(i)
    counts=(70,12)
    strata={}
    selected=[]
    for index,kind in enumerate((True,False)):
        names=sorted(kinds[kind])
        available={f:list(sorted(kinds[kind][f])) for f in names}
        chooser=random.Random(f"E103/native-small/{kind}")
        for ts in available.values():
            chooser.shuffle(ts)
        order=names.copy()
        chooser.shuffle(order)
        sub=defaultdict(list)
        while sum(len(v) for v in sub.values())<counts[index]:
            grew=False
            for f in order:
                if available[f]:
                    t=available[f].pop()
                    state=chooser.choice(kinds[kind][f][t])
                    sub[f].append([state])
                    selected.append(state)
                    grew=True
                    if sum(len(v) for v in sub.values())==counts[index]:
                        break
            assert grew
        assert set(names)==set(sub)
        full=[[kinds[kind][f][t] for t in sorted(kinds[kind][f])] for f in names]
        strata[kind]=(names,full,[sub[f] for f in names])
    n=STEPS[-1]
    decks={k:np.empty((n,24),dtype=np.int32) for k in ("small","full")}
    rng=np.random.default_rng(SEED)
    for kind,start,count in ((True,0,16),(False,16,8)):
        names,full,small=strata[kind]
        families=rng.integers(len(names),size=(n,count))
        p,q=rng.random((2,n,count))
        rot=rng.integers(8,size=(n,count))
        for key,buckets in (("full",full),("small",small)):
            for i,j in np.ndindex(n,count):
                group=buckets[families[i,j]]
                seq=group[int(p[i,j]*len(group))]
                context=seq[int(q[i,j]*len(seq))]
                decks[key][i,start+j]=8*context+rot[i,j]
    family_ids={f:i for i,f in enumerate(sorted({r["family"] for r in meta}))}
    classes=np.array([2*family_ids[r["family"]]+int(r["helpful"]) for r in meta])
    depths=np.array([r["depth"] for r in meta])
    ordered=decks["full"].copy()
    for i in range(0,n,CYCLE):
        flat=ordered[i:i+CYCLE].reshape(-1)
        cs=classes[flat//8]
        for c in np.unique(cs):
            slot=np.flatnonzero(cs==c)
            items=flat[slot]
            flat[slot]=items[np.argsort(depths[items//8],kind="stable")]
    decks["ordered"]=ordered
    decks["prior"]=decks["full"]
    return decks,sorted(selected),classes,depths


def check():
    spec=register()
    meta=read(OUT/"data.json")["parents"]
    decks,subset,classes,depths=draw_decks(meta)
    full=decks["full"]
    ordered=decks["ordered"]
    assert len(set(subset))==82 and set((decks["small"]//8).flatten())==set(subset)
    assert set((full//8).flatten())==set(range(len(meta)))
    assert np.array_equal(full%8,decks["small"]%8)
    assert all(np.array_equal(classes[v//8],classes[full//8]) for v in decks.values())
    for i in range(0,len(full),CYCLE):
        assert np.array_equal(np.sort(ordered[i:i+CYCLE].flatten()),np.sort(full[i:i+CYCLE].flatten()))
    avg={}
    for k,de in decks.items():
        by=depths[de//8].reshape(-1,CYCLE,24)
        avg[k]=[float(by[:,:16].mean()),float(by[:,-16:].mean())]
    assert avg["ordered"][0]<avg["ordered"][1] and np.any(ordered!=full)
    fingerprints={k:sha256(v.astype("<i4",copy=False).tobytes()).hexdigest() for k,v in decks.items()}
    course.register(OUT/"check.json",dict(code=spec["driver"],nested=subset,deck_sha=fingerprints,cycle=CYCLE,
                    exact_cycles=len(full)//CYCLE,per_arm_examples=int(full.size),mean_depth_first_last16=avg))
    print("Causal release decks",len(meta),len(subset),len(full)//CYCLE,avg,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    spec=register()
    checked=read(OUT/"check.json")
    assert checked["code"]==spec["driver"] and torch.cuda.is_available()
    nominations=read(small_study.OUT/"nominations.json")
    preferred=max((p for p in nominations["points"] if p["arm"] in ("pair","hard")),
                  key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"],p["arm"]=="pair"))
    course.register(OUT/"treatment.json",dict(prior_nomination=digest(small_study.OUT/"nominations.json"),selection=preferred))
    with patch.object(small_study,"OUT",OUT):
        data,tables,opts,_=small_study.load()
    decks,_,_,_=draw_decks(read(OUT/"data.json")["parents"])
    assert all(sha256(d.astype("<i4",copy=False).tobytes()).hexdigest()==checked["deck_sha"][k] for k,d in decks.items())
    held=read(FOLDER/"probe.json")
    points=[]
    for b in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,data=digest(OUT/"data.json"),
                            common=digest(OUT/"registration.json"),treatment=digest(OUT/"treatment.json"),deck=checked["deck_sha"][arm]))
            table=tables["prior" if arm=="prior" else preferred["arm"]].cuda()
            branch=dest/"models/warm"
            step=0
            if (branch/"state.pt").is_file() and not (branch/str(b)/"summary.json").exists():
                state=torch.load(branch/"state.pt",map_location="cpu",weights_only=False)
                assert state["registration"]==digest(dest/"registration.json") and state["step"]<=b
                step=state["step"]
                del state
            def draw(rng,options,unused):
                nonlocal step
                base,offset,_=options
                idx=paired.draw(rng,base,None)
                idx[72:]=offset+decks[arm][step]
                step+=1
                return idx
            def loss(q,idx,weight):
                return paired.cross_entropy(q,table[idx],weight)
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",PARENT),patch.object(trainer,"draw",draw),patch.object(trainer,"objective",loss):
                r=trainer.train("warm",b,data,opts,None,held)
            assert r["step"]==b
            points.append(dict(arm=arm,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,tables,table
    nominees={"held-"+arm:max((p for p in points if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for arm in ARMS}
    nominees["dev"]=max(points,key=lambda p:(p["dev"],p["stage"],-p["step"]))
    course.register(OUT/"nominations.json",dict(points=points,choices=nominees))
    known={}
    outcomes={}
    def online(p,budgets,seed):
        return transfer(f"true-release-{p['arm']}-{p['step']}",OUT/p["arm"]/"models/warm"/str(p["step"]),budgets,seed)
    for tag,p in nominees.items():
        if p["weights"] not in known:
            known[p["weights"]]=online(p,ONLINE,SEED)
        if (HERE/"verified-target.json").exists():
            return
        outcomes[tag]=known[p["weights"]]
    tag,best=max(((tag,p) for tag,group in outcomes.items() for p in group),key=lambda x:(x[1]["dev"],x[1]["stage"],-x[1]["budget"]))
    repeat=None
    if best["dev"]>37:
        repeat=online(nominees[tag],[b for b in ONLINE if b<=best["budget"]],SEED+1)
        if (HERE/"verified-target.json").exists():
            return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes,seed_repeat=repeat))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]:
        check()
    else:
        main()
