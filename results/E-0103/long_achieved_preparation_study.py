"""Подготовить одну модель на длинных достигнутых финишах и сравнить с её ближним контролем."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from archive_achieved_peak import PARENT
from consensus_student import Joined
import elite_initializer as original
from frontier_data import FOLDER
from long_achieved_course import probe
from long_achieved_pack import OUT
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read
import repeated_ride_training as positive

ARMS=("near","far")
ONLINE=(4096,16384,65536,131072)
draw_native=original.draw


def register():
    spec=dict(driver=digest(Path(__file__)),data_plan=digest(OUT/"data-registration.json"),donor=digest(PARENT/"weights.pt"),
              native=digest(original.OUT/"data.json"),preparer=digest(HERE/"elite_initializer.py"),
              transfer=digest(HERE/"own_grpo_transfer.py"),seed=SEED,device="cuda",steps=original.STEPS,online=ONLINE,
              design="Start both branches from the same real online34 checkpoint and fresh Adam .0001. Per batch keep 48 matched actually rewarded native actions on the known 428 original parents. Other 48 are native-physics successes on the same randomly selected reached-goal parent, orientation and relative time; only how far along its same physical path the finish lies differs. Keep original T=.25 return-weighted categorical loss and 96-example batch. Choose each nominee by held native40, d32, d16, lower budget. Also evaluate held near/far pairs on each frozen preparation. Transfer both into regular online G4/16-start GRPO. Compare actual new commands and greedy fixed dev separately.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def load():
    raw,native_fams,native_bounds=original.load()
    width=len(raw["action"])
    data={}
    opts={}
    for a in ARMS:
        with patch.object(positive,"OUT",OUT/a):
            more,fams,bounds=positive.load()
        data[a]={k:Joined(raw[k],more[k],width) for k in ("geometry","local","grids","action","reward")}
        opts[a]=(native_fams,native_bounds,width,fams,bounds)
    return data,opts


def sample(rng,options,unused):
    nf,nb,width,ff,fb=options
    native=draw_native(rng,nf,nb)
    other=positive.sample(rng,ff,fb,False)
    native[48:]=width+other[48:]
    return native


def check():
    spec=register()
    data,opts=load()
    native=opts["near"][2]
    rng0,rng1=np.random.default_rng(SEED),np.random.default_rng(SEED)
    for _ in range(500):
        near=sample(rng0,opts["near"],None)
        far=sample(rng1,opts["far"],None)
        assert np.array_equal(near[:48],far[:48]) and (near[:48]<native).all()
        ra=[]
        norm=[]
        spans=[]
        for a,v in zip(ARMS,(near,far),strict=True):
            z=v[48:]-native
            bound=opts[a][-1][1]
            code=np.searchsorted(bound[1:],z,side="right")
            span=bound[code+1]-bound[code]
            ra.append(code)
            norm.append((z-bound[code])/span)
            spans.append(span)
            assert np.all(data[a]["reward"][v]>=.849999)
        assert np.array_equal(*ra) and np.all(abs(norm[0]-norm[1])<=np.maximum(1/spans[0],1/spans[1])+1e-12)
    course.register(OUT/"check.json",dict(driver=spec["driver"],data=digest(OUT/"data.json"),pairs=500*48,native=500*48,
                      matched="family, training parent, orientation, continuous time quantile up to one native command",
                      physical=digest(OUT/"data-registration.json")))
    print("Paired near/far training draws",500*48,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    assert torch.cuda.is_available()
    spec=register()
    assert read(OUT/"check.json")["driver"]==spec["driver"]
    data,opts=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for b in original.STEPS:
        for a in ARMS:
            dest=OUT/"models"/a
            course.register(dest/"registration.json",dict(common=digest(OUT/"training-registration.json"),data=digest(OUT/"data.json"),arm=a))
            with patch.object(original,"OUT",dest),patch.object(original,"PARENT",PARENT),patch.object(original,"draw",sample):
                r=original.train("warm",b,data[a],opts[a],None,held)
            folder=dest/"models/warm"/str(b)
            points.append(dict(arm=a,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],reached_goal_probe=probe(folder),
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={a:max((r for r in points if r["arm"]==a),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    results={}
    for a,r in nominees.items():
        results[a]=transfer("long-goal-"+a,OUT/"models"/a/"models/warm"/str(r["step"]),ONLINE)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    elif sys.argv[1:]==["--check"]: check()
    else: main()
