"""Парное расширение 301 → 485 собственных выборов при том же семплере учебных ходов."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import leader39_choice_student as old
from early39_expand import OUT as BANK
from early_family39 import LEADER
from frontier_data import FOLDER
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read

OUT=HERE/"early39-size"
ARMS=("margin-native","margin-rotated","hard-rotated")
PREP=tuple(old.base.STEPS)
ONLINE=tuple(old.ONLINE[:3])


def register():
    bank=read(BANK/"data.json")
    assert bank["eligible"] and bank["previous"]==301 and len(bank["parents"])==485
    assert bank["parents"][:301]==read(old.OUT/"data.json")["parents"]
    assert read(old.OUT/"registration.json")["code"]==digest(Path(old.__file__))
    spec=dict(code=digest(Path(__file__)),parents=digest(BANK/"data.json"),reference=digest(old.OUT/"complete.json"),
              source=digest(LEADER/"weights.pt"),seed=SEED,device="cuda",arms=ARMS,prep=PREP,online=ONLINE,
              trainer=digest(Path(old.trainer.__file__)),sampler=digest(Path(old.base.__file__)),
              base=digest(Path(old.__file__)),transfer=digest(HERE/"own_grpo_transfer.py"),
              design="Compare the original 301 physically matched choice pairs with 485 train pairs. "
              "At each 96-input Adam update exactly retain the previous 48 free winning actions, 24 "
              "occupancy anchors, and for all 24 decision slots their class, family, and orientation. "
              "Conditional on those, independently replace a parent with a uniformly sampled new one "
              "with probability n_new/n_all. Therefore parents remain uniform within strata. "
              "Identical Adam .0001 from online GRPO 39, temperature .25, one return-weighted CE. "
              "Only volume changes within each paired arm. Same native margin, rotated margin and "
              "rotated one-hot as before. Assess native40/d32/d16 plus dev and stages at every cut. "
              "Nominate per arm by native40/d32/d16/earlier and one overall by dev/stage/earlier. "
              "For EVERY selected expanded arm and step, compare the exact 301 arm and step in "
              "G4x16 GRPO, fresh Adam .000025 through 1024,4096,16384 commands. Reuse earlier runs "
              "only at identical frozen boundaries and initial weights. Same direct 39 reference. "
              "If expanded exceeds 39 and both controls, repeat best such matched triple at seed+1 "
              "through that budget. Stop on verified online dev>=50. Greedy original view only.")
    course.register(OUT/"registration.json",spec)
    return spec


def prepare():
    with patch.object(old,"OUT",BANK):
        data,tables,opts,extra=old.load()
    original=[]
    replace={}
    for by_class in opts[2]:
        families=[]
        for parents in by_class:
            previous=[p for p in parents if p<301]
            recent=[p for p in parents if p>=301]
            assert previous
            families.append(previous)
            for p in previous:
                replace[p]=(len(recent)/len(parents),recent)
        original.append(families)
    return data,tables,(opts[0],opts[1],original),replace,extra


def draw(rng,opts,rotated,repl):
    x=old.draw(rng,opts,rotated)
    aux=np.random.Generator(rng.bit_generator.jumped(2))
    for j in range(72,96):
        pid,ori=divmod(int(x[j]-opts[1]),8)
        fraction,added=repl[pid]
        if aux.random()<fraction:
            x[j]=opts[1]+8*int(aux.choice(added))+ori
    return x


def check():
    torch.set_num_threads(1)
    spec=register()
    data,tables,opts,repl,extra=prepare()
    parents=read(BANK/"data.json")["parents"]
    with np.load(old.OUT/"native-states.npz",allow_pickle=False) as base:
        for k in base.files:
            assert np.array_equal(extra[k][:301*8],base[k])
    old_parents=read(old.OUT/"data.json")["parents"]
    for helpful,strata in zip((True,False),opts[2],strict=True):
        expected={}
        for i,p in enumerate(old_parents):
            if p["helpful"]==helpful:
                expected.setdefault(p["family"],[]).append(i)
        assert [expected[k] for k in sorted(expected)]==strata
    w=extra["winner"]
    assert len(w)==485*8 and len(repl)==301
    for target in ("margin","hard"):
        a=tables[target][-len(w):]
        assert np.array_equal(a.argmax(1).numpy(),w) and torch.allclose(a.sum(1),torch.ones(len(w)),atol=2e-6)
    assert np.array_equal(extra["prior"][::8].argmax(1),
                          np.where([p["helpful"] for p in parents],extra["loser"][::8],w[::8]))
    rng=[np.random.default_rng(SEED) for _ in range(3)]
    exposure=np.zeros(485,dtype=int)
    for _ in range(500):
        before=old.draw(rng[0],opts,True)
        after=draw(rng[1],opts,True,repl)
        native=draw(rng[2],opts,False,repl)
        assert np.array_equal(before[:72],after[:72]) and np.array_equal(native[:72],after[:72])
        assert np.array_equal((before[72:]-opts[1])%8,(after[72:]-opts[1])%8)
        assert np.all((native[72:]-opts[1])%8==0)
        indices=[(v[72:]-opts[1])//8 for v in (before,after,native)]
        assert np.array_equal(indices[1],indices[2])
        for j,(a,b) in enumerate(zip(*indices[:2],strict=True)):
            assert b==a or b>=301
            assert parents[a]["family"]==parents[b]["family"]
            assert parents[a]["helpful"]==parents[b]["helpful"]==(j<16)
            exposure[b]+=1
    assert exposure.min()>0 and exposure.sum()==12000
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),code=spec["code"],
        matched_batches=500,occurrences=exposure.tolist(),new_slots=int(exposure[301:].sum()),parents=485,
        previous_arrays_equal=True,native_orientation_matched=True))
    print("Paired expanded draws verified",int(exposure[301:].sum()),"new of",int(exposure.sum()),flush=True)


def main():
    spec=register()
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    assert torch.cuda.is_available()
    data,tables,opts,repl,_=prepare()
    held=read(FOLDER/"probe.json")
    points=[]
    trainer=old.trainer
    for step in PREP:
        for arm in ARMS:
            dest=OUT/arm
            target,mode=arm.split("-")
            course.register(dest/"registration.json",dict(arm=arm,common=digest(OUT/"registration.json")))
            table=tables[target].cuda()
            def sample(rng,options,unused): return draw(rng,options,mode=="rotated",repl)
            def loss(q,idx,weight): return old.paired.cross_entropy(q,table[idx],weight)
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",LEADER),\
                 patch.object(trainer,"draw",sample),patch.object(trainer,"objective",loss):
                reply=trainer.train("warm",step,data,opts,None,held)
            control=read(old.OUT/arm/"models/warm"/str(step)/"summary.json")
            points.append(dict(arm=arm,step=step,dev=reply["dev"],stage=reply["stage"],weights=reply["weights"],
                               control_dev=control["dev"],control_stage=control["stage"],control_weights=control["weights"],
                               **{k:reply["probe"][k]["wins"] for k in ("native","d32","d16")}))
            print("Expanded choice",arm,step,points[-1]["dev"],"old",control["dev"],flush=True)
    del data,tables,table
    select=[max((q for q in points if q["arm"]==arm),
                key=lambda q:(q["native"],q["d32"],q["d16"],-q["step"])) for arm in ARMS]
    select.append(max(points,key=lambda q:(q["dev"],q["stage"],-q["step"])))
    course.register(OUT/"nominations.json",dict(points=points,choices=select))
    pairs={}
    for q in select:
        arm,step=q["arm"],q["step"]
        name=f"{arm}-{step}"
        pairs[name]=[(f"{prefix}-{name}",root/arm/"models/warm"/str(step))
                     for prefix,root in (("own-choice39",old.OUT),("early485",OUT))]
    refs={"direct":("retention39-g1-direct",LEADER)}
    for arm,branches in pairs.items():
        for variant,branch in zip(("301","485"),branches,strict=True):
            refs[variant+"-"+arm]=branch
    outcomes={}
    def run(label,b,seed):
        origin,path=refs[label]
        result=transfer(origin,path,[b],seed)[0]
        dest=f"runs/grpo-g4-{origin}-s{seed}-elite-transfer/{b}"
        summary=read(HERE/dest/"summary.json")
        assert summary["config"]["source_weights"]==digest(path/"weights.pt")
        assert summary["weights"]==result["weights"]
        outcomes[label,b,seed]=dict(label=label,seed=seed,folder=dest,**result)
        return (HERE/"verified-target.json").exists()
    for b in ONLINE:
        for label in refs:
            if run(label,b,SEED): return
    candidates=[(arm,b) for arm in pairs for b in ONLINE if outcomes["485-"+arm,b,SEED]["dev"]>
                max(39,outcomes["301-"+arm,b,SEED]["dev"],outcomes["direct",b,SEED]["dev"])]
    if candidates:
        key=lambda p:(outcomes["485-"+p[0],p[1],SEED]["dev"],outcomes["485-"+p[0],p[1],SEED]["stage"],-p[1])
        arm,stop=max(candidates,key=key)
        for b in ONLINE:
            for label in ("direct","301-"+arm,"485-"+arm):
                if run(label,b,SEED+1): return
            if b==stop: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),
                    nominations=digest(OUT/"nominations.json"),outcomes=list(outcomes.values())))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    else: main()
