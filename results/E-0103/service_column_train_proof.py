"""Сопоставить оценки первой замены и реальные поездки десяти сетей фазы 220 на train."""
from collections import Counter
from pathlib import Path
import torch

from protocol import HERE, course, digest, read
from frontier_data import FOLDER
from service_radial47 import policy
from service_requiredtransfer194 import verify_tape
from retry_candidates import rides
from service_post48 import mask
import service_onecolumn49 as run

OUT=HERE/"column-train220"
ROOT=run.OUT
GROUPS=("all","moves","stations","axial","diagonal")
ARMS=tuple(mode+g for g in GROUPS for mode in run.MODES)
FILES=("retry_candidates","service_requiredtransfer194","service_radial47","service_onecolumn49",
       "service_post176","service_post49","service_post48","frontier_data","protocol")


def register():
    cfg=read(ROOT/"registration.json")
    assert cfg["train"]==digest(FOLDER/"train.json") and cfg["driver"]==digest(Path(run.__file__))
    assert cfg["weights"]==digest(run.ACTOR/"weights.pt")
    assert cfg["bank"]==digest(run.BANK/"result.json")
    assert read(ROOT/"complete.json")["registration"]==digest(ROOT/"registration.json")
    points=read(ROOT/"nominations.json")["nominees"]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),device="cpu",train=cfg["train"],
        actor=cfg["weights"],bank=cfg["bank"],phase=digest(ROOT/"complete.json"),nominations=digest(ROOT/"nominations.json"),
        weights={k:points[f"{ROOT.name}-{k}-0"]["weights"]for k in ARMS},
        methods={k:digest(HERE/(k+".py"))for k in FILES},groups=GROUPS,arms=ARMS,
        design="All joint preparations from phase 220 on the same 960 unrotated train tasks. "
        "Check each real first deviation and outcome against the single-deviation proxy. Separate "
        "unmeasured alternatives, preserved training wins, and 192 internal held starts. No fitting."))


def first_change(q,z,r,valid,original):
    choices=q.argmax(1)
    first={}
    for j in torch.where(choices!=z["action"])[0].tolist():
        i=int(z["index"][j])
        if i not in first:
            a=int(choices[j])
            first[i]=dict(step=int(z["step"][j]),action=a,value=float(r[j,a]),known=bool(valid[j,a]))
            assert first[i]["known"]or first[i]["value"]==0.
    picks=[first.get(i,dict(step=None,action=None,value=t["actual_return"],known=True))for i,t in enumerate(original)]
    return picks


def compare(rows,before,after,picks,keep):
    stats=Counter(dict(size=0,old=0,projected=0,new=0,gained=0,lost=0,projected_gain=0,projected_loss=0,
        changed=0,prior_wins_changed=0,not_measured=0,different_first=0,missed=0,added=0,unmeasured_success=0,
        commands=0,same_outcome=0))
    for i,(row,a,b,p)in enumerate(zip(rows,before,after,picks,strict=True)):
        if (i%5!=0)!=keep:continue
        assert row["name"]==a["name"]==b["name"]and "train"in row["name"]
        verify_tape(row,b)
        assert not a["success"]or a["actual_return"]>=.85
        observed=next((j for j,(l,r)in enumerate(zip(a["commands"],b["commands"]))if l!=r),None)
        if observed is None:assert a==b
        same=observed==p["step"]and (observed is None or int(b["commands"][observed])==p["action"])
        planned=p["value"]>0
        stats.update(size=1,old=int(a["success"]),projected=int(planned),new=int(b["success"]),
            gained=int(b["success"]and not a["success"]),lost=int(a["success"]and not b["success"]),
            projected_gain=int(planned and not a["success"]),projected_loss=int(a["success"]and not planned),
            changed=int(observed is not None),prior_wins_changed=int(observed is not None and a["success"]),
            not_measured=int(not p["known"]),different_first=int(not same),
            missed=int(planned and not b["success"]),added=int(not planned and b["success"]),
            unmeasured_success=int(not p["known"]and b["success"]),
            commands=b["steps"],same_outcome=int(planned==bool(b["success"])))
    assert stats["size"]==(768 if keep else 192)
    assert stats["old"]==(313 if keep else 76)
    assert stats["new"]==stats["old"]+stats["gained"]-stats["lost"]
    assert stats["new"]==stats["projected"]-stats["missed"]+stats["added"]
    return dict(stats)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    register()
    cfg=read(OUT/"registration.json")
    rows,old=run.fresh.source(run.TAG)
    z,(a,b,r),_=run.fresh.verified(run.TAG)
    valid=mask({k:t.numpy()for k,t in z.items()})
    assert len(old)==len(rows)==960 and sum(v["success"]for v in old)==389
    for row,t in zip(rows,old,strict=True):verify_tape(row,t)
    points=read(ROOT/"nominations.json")["nominees"]
    outcomes={}
    for arm in ARMS:
        path=ROOT/arm/"0"
        weights=cfg["weights"][arm]
        assert weights==digest(path/"weights.pt")
        model=policy(path/"weights.pt","cpu").requires_grad_(False)
        q=model.head(z["head"])
        picks=first_change(q,z,r,valid,old)
        expected=points[f"{ROOT.name}-{arm}-0"]["first_change"]
        checks={}
        records=[]
        for start in range(0,len(rows),24):
            file=OUT/arm/f"{start:04d}.json"
            if not file.exists():
                m=rides(model,rows[start:start+24],None,0)
                course.register(file,dict(weights=weights,records=m))
            info=read(file)
            assert info["weights"]==weights and len(info["records"])==24
            records.extend(info["records"])
            checks[file.name]=digest(file)
        fit=compare(rows,old,records,picks,True)
        held=compare(rows,old,records,picks,False)
        assert int(expected[1])==fit["projected"] and int(expected[4])==held["projected"]
        assert int(-expected[2])==fit["projected_loss"]
        if arm.startswith("safe"):assert fit["prior_wins_changed"]==fit["lost"]==0
        course.register(OUT/arm/"checks.json",dict(fit=fit,held=held,predictions=picks,files=checks))
        outcomes[arm]=dict(fit=fit,held=held,proof=digest(OUT/arm/"checks.json"))
        print(arm,*(f"{v['projected']}->{v['new']} +{v['gained']}-{v['lost']} unmeasured {v['not_measured']} diff {v['different_first']}"for v in (fit,held)),flush=True)
    total=sum(p[k]["commands"]for p in outcomes.values()for k in ("fit","held"))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes,
                                          commands=total,rides=len(outcomes)*960))
    print("verified",len(outcomes)*960,total,flush=True)


if __name__=="__main__":
    main()
