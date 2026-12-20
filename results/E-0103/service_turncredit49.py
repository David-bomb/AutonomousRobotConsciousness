"""Сопоставимое обучение семи нейронов на историях каждого из лидеров с 49."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
from service_radial47 import policy,ONLINE
from service_postcredit48_v2 import data_of,SOURCE,BANK
from service_wake48 import OUT as WAKE
from frontier_data import FOLDER
import service_wakecredit48 as shared


from service_wakecredit48 import UNITS,ARMS,T,LR,ONLINE_COLS
STEPS=(4,16,64)

def run(tag,previous,path,driver):
    if tag=="separate":
        import service_postrecall49 as fresh
    else:
        import service_post49 as fresh
    OUT=HERE/path
    INIT=fresh.PARENTS[tag]
    TRIAL=fresh.OUT/tag
    def register():
        spec=dict(driver=digest(Path(driver)),device="cuda",seed=SEED,weights=digest(INIT/"weights.pt"),reference=digest(SOURCE/"weights.pt"),
            parent=tag,code={f:digest(HERE/f)for f in ("service_turncredit49.py","service_wakecredit48.py",Path(fresh.__file__).name,
                "service_post48.py","service_postcredit48_v2.py","service_wake48.py","service_compact48.py",
                "service_radial47.py","service_lesson48.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
            bank=[digest(BANK/"0/result.json"),digest(TRIAL/"result.json")],train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
            prior=digest(WAKE/"screening.json"),units=UNITS,arms=ARMS,steps=STEPS,lr=LR,temperature_prepare=T,columns=ONLINE_COLS,
            T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
            design="Retune the 7 previous-action shifts, tied or independent, of a verified online 49 network. Compare first-change reward using phase 144 trajectories, current own trajectories, and their equal mixture. Each term keeps its own measured continuation. Compare only failures corrected, or corrections on former winners as well. After 4,16,64 steps, select best native/d32/d16/earlier per arm and separate best dev and stage. GRPO on service columns. Second seed above 48 vs same direct 49 reference. Verify at 50.")
        course.register(OUT/"registration.json",spec)

    def data(device):
        net=policy(INIT/"weights.pt",device).requires_grad_(False)
        result=[]
        for g,bundle in enumerate([data_of(0),fresh.verified(tag)]):
            z,(a,b,r),rescue=bundle
            actual=int(z["won"][z["step"]==0].sum())
            expected=read(TRIAL/"result.json")["counts"]["original"] if g else 373
            assert actual==expected
            x=z["head"].to(device)
            q=net.head(x)
            if g:
                assert torch.equal(q.argmax(1),a.to(device))
                assert torch.allclose(q,z["q"].to(device),atol=2.e-5)
            h=net.head[0](x)[:,UNITS]
            result.append(dict(x=x,q=q,h=h,w=net.head[2].weight[:,UNITS].T,prev=x[:,615:623],
                        a=a.to(device),b=b.to(device),reward=(r.to(device),rescue.to(device)),at=x[:,623]==1.))
        return result

    def nominate():
        z=data("cuda")
        results=[]
        for arm,step in [("direct",0)]+[(tagname,n) for n in STEPS for tagname in ARMS]:
            s=shared.point(z,arm,step)
            results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],
                                **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
        picks=results[:1]
        for arm in ARMS:
            picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
        for key in ("dev","stage"):
            other="stage" if key=="dev" else "dev"
            pick=max(results[1:],key=lambda p:(p[key],p[other],-p["step"]))
            if pick not in picks:picks.append(pick)
        nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
        course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

    for actor,score0 in ((SOURCE,48),(INIT,49)):
        proof=read(actor/"dev-native-cpu-replay.json")
        assert proof["dev"]==score0 and proof["weights"]==digest(actor/"weights.pt") and proof["all_records_equal"]
    with patch.object(shared,"OUT",OUT),patch.object(shared,"PREVIOUS",previous),patch.object(shared,"STEPS",STEPS),patch.object(shared,"INIT",INIT),patch.object(shared,"SOURCE",INIT),patch.object(shared,"data",data),patch.object(shared,"register",register),patch.object(shared,"nominate",nominate):
        if sys.argv[1:]==["--check"]:shared.check()
        elif not sys.argv[1:]:shared.main()
        else:raise SystemExit("Use --check or no arguments")
