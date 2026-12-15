"""Перенос полных успешных поездок из разных ориентаций с отбором нужных исправлений."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy,ONLINE
from service_path176 import ACTOR,TAG,checked,OUT as OLD
from service_prune176 import OUT as BANK,checked_bank
from service_post176 import verified,OUT as NATIVE
from service_detour48 import gap
import service_skillshift48 as core
import service_lessonclean49 as lesson
import service_shortturn49 as parent

OUT=HERE/"pathfit49"
PREVIOUS="linearstart49"
COLUMNS={"turn":list(range(615,624)),"service":core.ONLINE_COLS,"local":list(range(544,627))}
VARIANTS=("original","pruned","extra","double","long")
ARMS={layer+mode:(layer,mode) for layer in COLUMNS for mode in VARIANTS}
STEPS=(4,16,64)
LR=.0001
SOURCES=("service_path176","service_prune176","service_post176","service_post49","service_post48",
    "service_detour48","service_window_training","service_lessonclean49","service_skillshift48",
    "service_shortturn49","service_head_training","service_compact48","service_skills46_training",
    "service_lesson48","own_grpo_transfer","objectives","pooled_groups","night")


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        code={f+".py":digest(HERE/(f+".py"))for f in SOURCES},original=digest(OLD/"result.json"),
        solved=digest(BANK/"result.json"),native=digest(NATIVE/TAG/"result.json"),selection=digest(OUT/"selection.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),skills_val=digest(core.SKILLS/"validation.json"),
        layers=COLUMNS,variants=VARIANTS,arms=ARMS,steps=STEPS,lr=LR,margin=parent.MARGIN,preserve=parent.PRESERVE,
        columns=core.ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Frozen phase 176. Compare inverse-orientation successful tapes on 106 previously losing native "
        "train parents vs removal of dispensable corrections on the same 106. Also try only the 45 parents not "
        "previously rescued by native single-action search, their 22 two-change examples and 23 longer examples. "
        "The 192 diagnostic train parents excluded both from corrections and retention during preparation. "
        "Every parent has equal weight on disagreements and separately on agreements. Same 313 original native "
        "wins protected. Train nine previous-command columns, twenty service columns, or full 83 local. No labels "
        "from hand-designed paths or evaluation. Same online GRPO, seed and selection rules as phase 223.")
    course.register(OUT/"registration.json",spec)


def data(device):
    recs,orig=checked()
    records,clean=checked_bank()
    native,_,_=verified(TAG)
    ids=[t["index"] for t in records if t["fit"]]
    new=[t["index"] for t in records if t["fit"]and not t["old_parent"]]
    pair=[t["index"] for t in records if t["index"]in new and len(t["used"])==2]
    many=[i for i in new if i not in pair]
    subsets=dict(original=ids,pruned=ids,extra=new,double=pair,long=many)
    assert [len(subsets[k])for k in VARIANTS]==[106,106,45,22,23]
    assert set(ids)=={t["index"]for t in recs if not t["native_first_ok"]and t["fit"]}
    assert all(i%5 for i in ids)
    keep=(native["won"]>0)&(native["index"]%5!=0)
    assert len(native["index"][keep].unique())==313
    course.register(OUT/"selection.json",dict(train_index=subsets,retained=native["index"][keep].unique().tolist()))
    parts=[]
    tables={}
    start=0
    for name,d in (("original",orig),("pruned",clean)):
        sel=torch.isin(d["index"],torch.tensor(ids))
        parts.append({k:d[k][sel] for k in ("head","index","step","change","action")})
        indices=parts[-1]["index"]
        for key,subset in subsets.items():
            if (key=="original")!=(name=="original"):continue
            tables[key]=[(i,torch.where(indices==i)[0]+start)for i in subset]
        start+=len(indices)
    def both(key):return torch.cat([d[key]for d in parts])
    x=both("head")
    change=both("change")
    assert change.dtype==torch.bool and not torch.isin(both("index"),native["index"][keep]).any()
    assert [int(d["change"].sum()) for d in parts]==[345,243]
    joined=torch.cat([x,native["head"][keep]]).to(device)
    labels=torch.cat([both("action"),native["action"][keep]]).to(device)
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    h=net.head[0](joined)
    w=net.head[2].weight
    bias=net.head[2].bias
    q=net.head(joined)
    matched=q.argmax(1)==labels
    assert matched[start:].all() and torch.equal(~matched[:start].cpu(),change)
    target=torch.where(matched,(gap(q,labels)*.5).clamp(min=0.,max=.05),parent.MARGIN)
    mass={}
    summary={}
    for key,rows in tables.items():
        learn=lesson.balanced(change,rows)
        retain=lesson.balanced(~change,rows)
        assert not ((learn>0)&(retain>0)).any()
        assert abs(float(learn.sum())-1)<1.e-5 and abs(float(retain.sum())-1)<1.e-5
        assert all(abs(float(learn[slots].sum())-1./len(rows))<1.e-5 for _,slots in rows)
        mass[key]=(learn+parent.PRESERVE[0]*retain).to(device)
        summary[key]=dict(tasks=len(rows),corrections=int((learn>0).sum()),initial=int(((learn>0)&(both("step")==0)).sum()),
            retained=int((retain>0).sum()),native=int(keep.sum()))
    return dict(x=joined,q=q,a=labels,h=h,w=w,b=bias,target=target,matched=matched,size=start,
        mass=mass,summary=summary,inputs={k:joined[:,cols]for k,cols in COLUMNS.items()})


def check():
    torch.set_num_threads(1)
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"]==digest(ACTOR/"weights.pt")
    z=data("cpu")
    keys=[sha256(x.tobytes()).digest()for x in z["x"].numpy()]
    by_mode={}
    for mode in VARIANTS:
        labels={}
        # Conflicts are checked inside a single fit. Original and pruned choices are never trained jointly.
        use=torch.cat((z["mass"][mode]>0,torch.ones(len(keys)-z["size"],dtype=torch.bool)))
        for i in torch.where(use)[0].tolist():
            a=int(z["a"][i])
            assert labels.setdefault(keys[i],a)==a
        by_mode[mode]=dict(distinct=len(labels),conflicts=0)
    logs={}
    for arm,(layer,mode)in ARMS.items():
        d=lesson.parameter(z,layer).requires_grad_(True)
        v=parent.loss(z,arm,d)
        v.backward()
        assert v>0 and torch.isfinite(d.grad).all() and d.grad.norm()>0
        test=-.0001*d.grad/d.grad.norm()
        with torch.no_grad():
            net=policy(ACTOR/"weights.pt","cpu").requires_grad_(False)
            count=lesson.write(net,layer,test)
            assert count>0
            error=(net.head(z["x"])-lesson.predict(z,layer,test)).abs().max()
            new=parent.loss(z,arm,test)
            assert error<2.e-5 and new<v
        logs[arm]=dict(before=float(v.detach()),after=float(new),norm=float(d.grad.norm()),error=float(error))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),cases=z["summary"],tests=logs,inputs=by_mode))
    print("verified",len(logs),z["summary"])


if __name__=="__main__":
    with patch.multiple(parent,OUT=OUT,PREVIOUS=PREVIOUS,COLUMNS=COLUMNS,ARMS=ARMS,VARIANTS=VARIANTS,
            STEPS=STEPS,LR=LR,register=register,data=data),patch.object(lesson,"COLUMNS",COLUMNS):
        if sys.argv[1:]==["--check"]:check()
        elif not sys.argv[1:]:
            with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=parent.nominate):core.main()
        else:raise SystemExit("Use --check or no arguments")
