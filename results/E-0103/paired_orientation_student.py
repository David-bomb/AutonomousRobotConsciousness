"""Перенести физические повороты удачных решений двух учителей в обычную слепую сеть."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import elite_initializer as trainer
import paired_policy_student as paired
from frontier_data import FOLDER
from paired_orientation_audit import OUT as AUDIT
from policy_impl import SIDE, encode
from protocol import HERE, SEED, course, digest, read
from rotation_probe import action_map, transformed

OUT=HERE/"paired-orientation-student"
STEPS=(128,512,2048)


def register():
    assert read(AUDIT/"result.json")["eligible"]
    control=read(paired.OUT/"nominations.json")["nominees"]["hard"]
    assert control["step"] in STEPS
    spec=dict(driver=digest(Path(__file__)),audit=digest(AUDIT/"result.json"),paired=digest(paired.OUT/"training-registration.json"),
              trainer=digest(HERE/"elite_initializer.py"),controls=digest(paired.OUT/"complete.json"),seed=SEED,device="cuda",
              budgets=STEPS,online=paired.ONLINE,donor=digest(paired.PARENT/"weights.pt"),
              design="Change only the orientation shown for the final 24 disagreement labels of the established 96-example "
              "hard-target preparation; sample one of eight physically validated orientations per example. The other 48 native "
              "successes and 24 teacher anchor observations, sampled family, parent, physical decision, reward, source34, "
              "cross entropy/T=.25 and fresh Adam .0001 match the completed native-only preparation. Draw orientations "
              "from a disjoint jumped RNG without advancing the native sampler. Compare at the exact same effective "
              "128/512/2048 updates. Nominate by held native40/d32/d16/earlier update and transfer one single network to "
              "the same ordinary G4 16-start online course for four budgets, compared with the completed native-only "
              "control. All rollout/evaluation inputs use the original single view. No rotated voting or teacher at inference.")
    course.register(OUT/"registration.json",spec)
    return spec


def load():
    base,targets,opts,lookup=paired.load()
    offset=len(base["action"])
    where=np.full(len(lookup),-1,dtype=np.int32)
    by_case={}
    report=read(AUDIT/"result.json")
    for tid,sha in report["cases"].items():
        file=AUDIT/"cases"/(tid+".json")
        assert digest(file)==sha
        by_case[tid]={(v["source"],v["step"]):v for v in read(file)["results"]}
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    extras={k:[] for k in ("geometry","local","grids","action","reward")}
    for i,(tid,tag) in enumerate(lookup):
        if tag["kind"]!="decision": continue
        v=by_case[tid][tag["source"],tag["step"]]
        assert v["winner"]==tag["winner"] and v["labels"][0]==tag["cmd"]
        where[i]=offset+len(extras["action"])
        for ori in range(8):
            mirror,turns=divmod(ori,4)
            moves=action_map(turns,bool(mirror))
            env=course.CourseRide(transformed(tasks[tid],turns,bool(mirror)))
            for a in v["commands"][:tag["step"]]: assert not env.step(moves[int(a)])[1]
            grid,geo,vec=encode(env.view())
            canvas=np.zeros((SIDE,SIDE),np.uint8)
            canvas[:grid.shape[0],:grid.shape[1]]=grid
            for k,value in zip(extras,(geo,vec,canvas,v["labels"][ori],tag["reward"]),strict=True):
                extras[k].append(value)
    assert len(extras["action"])==221*8
    joined={k:paired.Joined(base[k],np.asarray(v,dtype=base[k][np.array([0])].dtype),offset) for k,v in extras.items()}
    return joined,targets["hard"],(opts,where),base


def draw(rng,options,unused,override=None):
    opts,where=options
    indices=paired.draw(rng,opts,None)
    variants=np.random.Generator(rng.bit_generator.jumped()).integers(8,size=24) if override is None else override
    start=where[indices[72:]-opts[2]]
    assert (start>=0).all()
    indices[72:]=start+variants
    return indices


def check():
    spec=register()
    sets,table,options,base=load()
    opts,where=options
    starts=np.nonzero(where>=0)[0]
    orig=opts[2]+starts
    copies=where[starts]
    assert len(starts)==221
    for field in ("grids","local","geometry","reward"):
        assert np.array_equal(base[field][orig],sets[field][copies])
    assert torch.equal(table[base["action"][orig]],table[sets["action"][copies]])
    gens=[np.random.default_rng(SEED) for _ in range(2)]
    seen=set()
    for _ in range(500):
        a=paired.draw(gens[0],opts,None)
        b=draw(gens[1],options,None)
        assert gens[0].bit_generator.state==gens[1].bit_generator.state and np.array_equal(a[:72],b[:72])
        diff=b[72:]-where[a[72:]-opts[2]]
        assert np.min(diff)>=0 and np.max(diff)<8 and np.array_equal(base["reward"][a],sets["reward"][b])
        seen.update(diff.tolist())
    assert seen==set(range(8))
    course.register(OUT/"check.json",dict(code=spec["driver"],identical_native_decisions=len(starts),matched_batches=500,
                    source_rows_per_batch=96,orientations=sorted(seen),replayed=digest(AUDIT/"result.json")))
    print("Paired orientation augmentation verified",len(starts),500,sorted(seen),flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert read(OUT/"check.json")["code"]==spec["driver"] and torch.cuda.is_available()
    sets,table,opts,_=load()
    table=table.cuda()
    def loss(q,ids,weight): return paired.cross_entropy(q,table[ids],weight)
    held=read(FOLDER/"probe.json")
    points=[]
    for b in STEPS:
        with patch.object(trainer,"OUT",OUT),patch.object(trainer,"PARENT",paired.PARENT),patch.object(trainer,"draw",draw),patch.object(trainer,"objective",loss):
            r=trainer.train("warm",b,sets,opts,None,held)
        points.append(dict(step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                           **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    nom=max(points,key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"]))
    course.register(OUT/"nominations.json",dict(points=points,nominee=nom,control=read(paired.OUT/"nominations.json")["nominees"]["hard"]))
    outcomes=paired.transfer("suffix-policy-physical-orientation",OUT/"models/warm"/str(nom["step"]),paired.ONLINE)
    if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(online=outcomes,native_control=read(paired.OUT/"complete.json")["outcomes"]["hard"],
                    registration=digest(OUT/"registration.json")))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
