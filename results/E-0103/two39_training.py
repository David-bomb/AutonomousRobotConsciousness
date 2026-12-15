"""Сохранять на двух связанных учебных развилках раннее решение или оба решения."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import early39_size as control
from early_family39 import LEADER
from frontier_data import FOLDER
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read
from two39_pack import OUT as BANK

OUT=HERE/"two39-training"
PREP=control.PREP
ONLINE=control.ONLINE
ARMS=("first","both")
BASE="hard-rotated"


def register():
    bank=read(BANK/"data.json")
    assert bank["eligible"] and bank["parents"][:485]==read(control.BANK/"data.json")["parents"]
    spec=dict(code=digest(Path(__file__)),device="cuda",seed=SEED,source=digest(LEADER/"weights.pt"),
              data=digest(BANK/"data.json"),control=digest(control.OUT/"registration.json"),
              prior=digest(Path(control.__file__)),trainer=digest(Path(control.old.trainer.__file__)),
              transfer=digest(HERE/"own_grpo_transfer.py"),prep=PREP,online=ONLINE,arms=ARMS,
              design="Start with the exact expanded 485 hard-rotated sampler. Of 96 per update keep "
              "48 self-wins, 24 anchors, 8 protective cases and all family choices. Among 16 helpful cases "
              "pair slots of one family in encounter order. With probability 1/2 for each available pair "
              "draw a new successful native trajectory of the same family. First: put only the earlier "
              "correction in the first slot and retain the standard 485 case in the second. Both: same "
              "first plus matching later action, same physical orientation, in second slot. Reference: "
              "unchanged 485 inputs. Thus only second-slot inputs differ between first and both. "
              "One return-weighted CE, native commands, fresh Adam .0001, T=.25. Nominate per arm on "
              "native40/d32/d16/earlier and one overall on dev/stage/earlier. For each distinct nominated "
              "step run both arms and exact 485 control out to same 1024/4096/16384 with standard "
              "G4x16 GRPO, fresh Adam .000025. Repeat the best triplet to peak at seed+1 if either "
              "exceeds 39 and 485 at matched budget. Stop only on verified online dev>=50 or operator.")
    course.register(OUT/"registration.json",spec)
    return spec


def load():
    _,_,opts,repl,_=control.prepare()
    with patch.object(control.old,"OUT",BANK):
        data,tables,other,extra=control.old.load()
    assert opts[1]==other[1]
    parents=read(BANK/"data.json")["parents"]
    assert (len(parents)-485)%2==0
    families=[p["family"] for p in parents[:485]]
    by_family=defaultdict(list)
    for i in range(485,len(parents),2):
        a,b=parents[i:i+2]
        assert a["task"]==b["task"] and a["family"]==b["family"] and a["step"]<b["step"]
        by_family[a["family"]].append(i)
    return data,tables["hard"],(opts,repl,families,dict(by_family)),extra


def draw(rng,options,arm):
    opts,repl,families,by_family=options
    ids=control.draw(rng,opts,True,repl)
    paired=np.random.Generator(rng.bit_generator.jumped(3))
    waiting={}
    for j in range(72,88):
        fam=families[int((ids[j]-opts[1])//8)]
        if fam not in by_family: continue
        if fam not in waiting:
            waiting[fam]=j
            continue
        i=waiting.pop(fam)
        if paired.random()>=.5: continue
        ori=int((ids[i]-opts[1])%8)
        route=int(paired.choice(by_family[fam]))
        ids[i]=opts[1]+route*8+ori
        if arm=="both": ids[j]=ids[i]+8
    return ids


def check():
    torch.set_num_threads(1)
    spec=register()
    data,targets,options,extra=load()
    opts,repl,_,_=options
    offset=opts[1]
    parents=read(BANK/"data.json")["parents"]
    assert len(extra["winner"])==8*len(parents)
    with np.load(control.BANK/"native-states.npz",allow_pickle=False) as archive:
        for k in archive.files: assert np.array_equal(extra[k][:485*8],archive[k])
    assert np.array_equal(targets[-len(extra["winner"]):].argmax(1).numpy(),extra["winner"])
    assert np.array_equal(extra["prior"][485*8::8].argmax(1),extra["loser"][485*8::8])
    rng=[np.random.default_rng(SEED) for _ in range(3)]
    use=Counter()
    for _ in range(500):
        baseline=control.draw(rng[0],opts,True,repl)
        a=draw(rng[1],options,"first")
        b=draw(rng[2],options,"both")
        assert rng[0].bit_generator.state==rng[1].bit_generator.state==rng[2].bit_generator.state
        assert np.array_equal(a[:72],baseline[:72]) and np.array_equal(b[:72],baseline[:72])
        assert np.array_equal(a[88:],baseline[88:]) and np.array_equal(b[88:],baseline[88:])
        starts=set()
        for z,u,v in zip(baseline[72:88],a[72:88],b[72:88],strict=True):
            orig,one,two=[parents[(n-offset)//8] for n in (z,u,v)]
            assert orig["family"]==one["family"]==two["family"] and orig["helpful"] and two["helpful"]
            if u!=z:
                assert v==u and one["which"]==0 and (u-z)%8==0
                starts.add(int(u))
                use[one["task"]]+=1
            if v!=u:
                assert u==z and two["which"]==1 and int(v)-8 in starts
                starts.remove(int(v)-8)
        assert not starts
    assert len(use)==(len(parents)-485)//2
    course.register(OUT/"check.json",dict(code=spec["code"],registration=digest(OUT/"registration.json"),
                checks=500,occurrences=use,total=sum(use.values()),original_485_verified=True))
    print("Matching triple",len(use),sum(use.values()),flush=True)


def main():
    register()
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    assert torch.cuda.is_available() and (control.OUT/"complete.json").exists()
    data,hard,options,_=load()
    trainer=control.old.trainer
    held=read(FOLDER/"probe.json")
    table=hard.cuda()
    points=[]
    for step in PREP:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,common=digest(OUT/"registration.json")))
            def sample(rng,opts,unused): return draw(rng,options,arm)
            def loss(q,idx,weight): return control.old.paired.cross_entropy(q,table[idx],weight)
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",LEADER),\
                 patch.object(trainer,"draw",sample),patch.object(trainer,"objective",loss):
                s=trainer.train("warm",step,data,options[0],None,held)
            ref=read(control.OUT/BASE/"models/warm"/str(step)/"summary.json")
            points.append(dict(arm=arm,step=step,dev=s["dev"],stage=s["stage"],weights=s["weights"],
                               control_dev=ref["dev"],control_stage=ref["stage"],control_weights=ref["weights"],
                               **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
            print("Two decisions",arm,step,s["dev"],ref["dev"],flush=True)
    del data,table,hard
    picks=[max((q for q in points if q["arm"]==arm),key=lambda q:(q["native"],q["d32"],q["d16"],-q["step"])) for arm in ARMS]
    picks.append(max(points,key=lambda q:(q["dev"],q["stage"],-q["step"])))
    course.register(OUT/"nominations.json",dict(points=points,choices=picks))
    steps=sorted({p["step"] for p in picks})
    outputs={}
    def one(step,arm,b,seed):
        name,path=((f"early485-{BASE}-{step}",control.OUT/BASE) if arm=="reference" else (f"two39-{arm}-{step}",OUT/arm))
        parent=path/"models/warm"/str(step)
        q=transfer(name,parent,[b],seed)[0]
        dest=f"runs/grpo-g4-{name}-s{seed}-elite-transfer/{b}"
        measured=read(HERE/dest/"summary.json")
        assert measured["weights"]==q["weights"] and measured["config"]["source_weights"]==digest(parent/"weights.pt")
        outputs[step,arm,b,seed]=dict(step=step,arm=arm,seed=seed,folder=dest,**q)
        return (HERE/"verified-target.json").exists()
    for b in ONLINE:
        for step in steps:
            for arm in ("reference",*ARMS):
                if one(step,arm,b,SEED): return
    candidates=[v for (step,arm,b,seed),v in outputs.items()
                if arm in ARMS and v["dev"]>max(39,outputs[step,"reference",b,seed]["dev"])]
    if candidates:
        winner=max(candidates,key=lambda q:(q["dev"],q["stage"],-q["budget"]))
        for b in ONLINE:
            for arm in ("reference",*ARMS):
                if one(winner["step"],arm,b,SEED+1): return
            if b==winner["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=list(outputs.values())))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    else: main()
