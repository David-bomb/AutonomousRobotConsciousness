"""Сопоставимое обучение только первой команды двух сетей фазы 170."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,digest,course,read,SEED
from service_start49_training import load,source,ROOT
from service_postcredit48_v2 import data_of,BANK
import service_firstgreedy48 as core
from service_firstgreedy48 import data,synth,candidates,window,ONLINE_COLS,state,audit,best,stats,GROUPS,ARMS,STEPS,SCALES,ONLINE,FOLDER

@torch.inference_mode()
def check(OUT,SOURCE,register,tag):
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=data("cpu")
    old,(_,_,r),_=data_of(0)
    x=old["head"][old["step"]>0]
    assert len(x)==41981 and (x[:,623]==0).all()
    initial=synth([],"cpu")
    ref=initial.head(x)
    # Old states are an independent invariance probe. Their actions belonged to 144.
    assert torch.isfinite(ref).all() and len(ref)==len(x)
    cases=[(k,v)for k,v in zip([0,5,7,10,30,110,127],[-1.,.04,.05,.5,1.5,-.4,-2.],strict=True)]
    q=z["q"]
    error=0.
    for i,case in enumerate(cases,1):
        pred=candidates(z,q,[case])[0]
        net=synth(cases[:i],"cpu")
        now=net.head(z["x"])
        assert torch.allclose(pred,now,rtol=0.,atol=2.e-5) and torch.equal(net.head(x),ref)
        error=max(error,float((pred-now).abs().max()))
        with patch.object(window,"COLUMNS",ONLINE_COLS):assert window.diff(state(SOURCE),net.state_dict())==i
        q=now
    measures=audit(z,initial)
    assert sum(measures[k][1] for k in ("native-fit","native-unused"))==read(ROOT/tag/"result.json")["counts"][0]["greedy"]
    for rot in (1,4):
        for safe in (False,True):
            t,Q,trace=best(z,z["q"],[],GROUPS["first"][:3],z["fit"][rot],safe)
            if t:
                lst=stats(z,Q[None],z["fit"][rot])[0].tolist()
                assert lst==trace["verified"][-1][1] and (not safe or lst[2]==0)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),before=measures,
        error=error,continuation=len(x),unchanged_after_any_move=True,shifts=cases))
    print(read(OUT/"check.json"),flush=True)


def run(tag,previous,path,driver):
    OUT=HERE/path
    SOURCE=source(tag)
    def register():
        spec=dict(driver=digest(Path(driver)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),origin=tag,
            code={f:digest(HERE/f)for f in ("service_start49_training.py","service_start49.py","service_firstgreedy49.py","service_firstgreedy48.py",
                "service_postcredit48_v2.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
            baseline=digest(ROOT/tag/"result.json"),later=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
            groups=GROUPS,arms=ARMS,steps=STEPS,scales=SCALES,columns=ONLINE_COLS,
            T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
            design="Match 182 with the native phase 170 starting weights and this network's own greedy continuations for all 30720 first actions. Column 623 of the first affine layer is the sole parameter column changed in preparation and GRPO. Fit on 768 of 960 parents across native or four rotations. Compare 16 vs 128 units and preservation of training successes vs free search. Report remaining 192. Top nonduplicate shifts at 1,4,8 improvements or final level and frozen start control. Same invariant after a physical attempt even if it hit a wall. Repeat above 48, stop at confirmed 50.")
        course.register(OUT/"registration.json",spec)
    with patch.object(core,"OUT",OUT),patch.object(core,"PREVIOUS",previous),patch.object(core,"SOURCE",SOURCE),patch.object(core,"load",lambda:load(tag)),patch.object(core,"register",register):
        if sys.argv[1:]==["--check"]:check(OUT,SOURCE,register,tag)
        elif not sys.argv[1:]:core.main()
        else:raise SystemExit("Use --check or no arguments")
