"""Перенос успешных учебных маршрутов GRPO с проверкой противоречий в командах."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from service_radial47 import policy,state,ONLINE
from service_clean194 import OUT as BANK,verify,ACTOR,FOLDER
import service_guard49 as guard
import service_skillshift48 as core
import service_compact48 as compact
import service_head_training as head
from service_detour48 import gap
from service_skills46_training import service

OUT=HERE/"lessonclean49"
PREVIOUS="firstmargin49"
STEPS=(8,32,128)
LR=.00025
COLUMNS=dict(service=core.ONLINE_COLS,local=list(range(544,627)),output=[])
VARIANTS=("original","filtered","short","closest")
ARMS={layer+mode:(layer,mode) for layer in COLUMNS for mode in VARIANTS}
PRESERVE=(10.,80.)
MARGIN=.025


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_clean194.py","service_requiredtransfer194.py",
            "service_guard49.py","service_skillshift48.py","service_detour48.py","service_compact48.py",
            "service_post176.py","service_post49.py","service_post48.py","service_skills46_training.py",
            "service_window_training.py","service_head_training.py","service_lesson48.py","own_grpo_transfer.py",
            "pooled_groups.py","objectives.py","night.py")},
        earlier=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"),observations=guard.manifest(),
        variants=VARIANTS,layers=COLUMNS,arms=ARMS,steps=STEPS,lr=LR,margin=MARGIN,preserve=PRESERVE,
        columns=core.ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Compare 55 matched sampled successful train detours before and after removing repeated input "
        "segments, 34 initially consistent tapes and the closest shortened tape per training parent. Every "
        "shortened tape has been physically replayed to success. Compare service columns, all 83 local columns, "
        "and final projection. Squared margin objective balanced by parent and tape within mismatches and "
        "matches, plus retention on 20379 actions from 389 initial successful train rides. No teacher input "
        "in evaluation. Continue all 32-step models and the best other dev point per preparation variant "
        "if at least 49; any 50+ point is tried first. Pooled GRPO and second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def weights(records):
    sequence={}
    for v in records:
        if not v["accepted"]:continue
        row=v["task"]
        best=sequence.get(row)
        rank=(v["short_errors"],-v["replay"]["actual_return"],len(v["commands"]),v["index"])
        if best is None or rank<best:sequence[row]=rank
    closest={v[-1]for v in sequence.values()}
    assert len(closest)==15
    parts=[]
    labels=[]
    tables={k:[]for k in VARIANTS}
    starts=0
    for v in records:
        if not v["accepted"]:continue
        i=v["index"]
        with np.load(BANK/"inputs"/f"{i:03d}.npz",allow_pickle=False)as data:
            x,a,scores,selected=[torch.from_numpy(data[k])for k in ("head","action","scores","chosen")]
        assert v["original"]["success"] and v["replay"]["success"] and v["same_inputs"]
        assert "".join(map(str,a.tolist()))==v["original"]["commands"]
        assert "".join(map(str,a[selected].tolist()))==v["commands"]==v["replay"]["commands"]
        assert (scores.argmax(1)!=a).sum()==v["errors"]
        parts.append(x)
        labels.append(a)
        tables["original"].append((v["task"],torch.arange(len(a))+starts))
        tables["short"].append((v["task"],selected+starts))
        if v["conflict_min"]==0:tables["filtered"].append((v["task"],selected+starts))
        if i in closest:tables["closest"].append((v["task"],selected+starts))
        starts+=len(a)
    assert [len(tables[k])for k in VARIANTS]==[55,34,55,15]
    return torch.cat(parts),torch.cat(labels),tables


def balanced(mask,items):
    kept=[(task,index[mask[index]])for task,index in items if mask[index].any()]
    sizes=Counter(task for task,index in kept)
    out=torch.zeros(len(mask))
    for task,index in kept:
        out[index]=1./(len(sizes)*sizes[task]*len(index))
    assert torch.allclose(out.sum(),torch.tensor(1.))
    return out


def data(device):
    x,a,tables=weights(verify())
    control,_,_,actions=guard.train_set(device)
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    size=len(x)
    joined=torch.cat([x.to(device),control])
    labels=torch.cat([a.to(device),actions])
    h=net.head[0](joined)
    w=net.head[2].weight
    bias=net.head[2].bias
    q=net.head(joined)
    matched=q.argmax(1)==labels
    assert matched[size:].all() and len(control)==20379
    target=torch.where(matched,(gap(q,labels)*.5).clamp(min=0.,max=.05),MARGIN)
    ok=matched[:size].cpu()
    mass={}
    summary={}
    for key,items in tables.items():
        updated=balanced(~ok,items)
        same=balanced(ok,items)
        mass[key]=(updated+PRESERVE[0]*same).to(device)
        pos=torch.cat([index for _,index in items])
        summary[key]=dict(rides=len(items),tasks=len({t for t,i in items}),steps=len(pos),errors=int((~ok[pos]).sum()))
    assert [summary[k]["steps"]for k in VARIANTS[:3]]==[5960,1715,3843]
    assert [summary[k]["errors"]for k in VARIANTS[:3]]==[1687,363,782]
    return dict(x=joined,q=q,a=labels,h=h,w=w,b=bias,target=target,matched=matched,size=size,
        mass=mass,summary=summary,inputs={k:joined[:,cols]for k,cols in COLUMNS.items()if cols})


def parameter(z,layer):
    return z["h"].new_zeros((128,len(COLUMNS[layer])) if layer!="output"else(8,128))


def predict(z,layer,d):
    if layer=="output":return z["h"].relu()@(z["w"]+d).T+z["b"]
    return (z["h"]+z["inputs"][layer]@d.T).relu()@z["w"].T+z["b"]


def loss(z,tag,d):
    layer,mode=ARMS[tag]
    q=predict(z,layer,d)
    terms=(z["target"]-gap(q,z["a"])).relu().square()
    n=z["size"]
    return (terms[:n]*z["mass"][mode]).sum()+PRESERVE[1]*terms[n:].mean()


def write(net,layer,d):
    if layer=="output":net.head[2].weight+=d
    else:net.head[0].weight[:,COLUMNS[layer]]+=d
    before=state(ACTOR)
    count=0
    for k,W in net.state_dict().items():
        diff=W.cpu()!=before[k]
        count+=int(diff.sum())
        if layer=="output"and k=="head.2.weight":diff[:]=False
        if layer!="output"and k=="head.0.weight":diff[:,COLUMNS[layer]]=False
        assert torch.isfinite(W).all() and not diff.any()
    return count


def quality(z,q,mode):
    n=z["size"]
    ok=q.argmax(1)==z["a"]
    used=z["mass"][mode]>0
    return dict(gained=int((ok[:n]&~z["matched"][:n]&used).sum()),lost=int((~ok[:n]&z["matched"][:n]&used).sum()),
                changed_anchors=int((~ok[n:]).sum()))


def check():
    torch.set_num_threads(1)
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"]==digest(ACTOR/"weights.pt")
    z=data("cpu")
    logs={}
    for arm,(layer,mode) in ARMS.items():
        d=parameter(z,layer).requires_grad_(True)
        v=loss(z,arm,d)
        v.backward()
        assert v>0 and torch.isfinite(d.grad).all() and d.grad.norm()>0
        test=-.001*d.grad/d.grad.norm()
        with torch.no_grad():
            net=policy(ACTOR/"weights.pt","cpu").requires_grad_(False)
            size=write(net,layer,test)
            assert size>0
            error=(net.head(z["x"])-predict(z,layer,test)).abs().max()
            assert error<2.e-5
            new=loss(z,arm,test)
            assert new<v
        logs[arm]=dict(before=float(v.detach()),after=float(new),norm=float(d.grad.norm()),error=float(error))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),cases=z["summary"],tests=logs))
    print("verified",len(logs),z["summary"])


def point(z,arm,n):
    path=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (path/"summary.json").exists():
        return head.cached(path,cfg)
    course.register(path/"config.json",cfg)
    net=policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
    if n:
        layer,mode=ARMS[arm]
        d=parameter(z,layer)
        with patch.object(compact,"OUT",OUT):
            value=compact.fit(arm,path,[d],lambda param:loss(z,arm,param),LR,n)
        count=write(net,layer,d.detach())
        q=net.head(z["x"])
        assert torch.allclose(q,predict(z,layer,d.detach()),atol=2.e-5,rtol=0.) and count>0
        course.register(path/"fit.json",dict(loss=value,changed=count,after=quality(z,q,mode)))
    s=head.evaluate(net,path,cfg)
    if not n:assert read(path/"dev/rides.json")==read(ACTOR/"dev/rides.json")
    return s


def nominate():
    z=data("cuda")
    assert z["summary"]==read(OUT/"check.json")["cases"]
    rows=[]
    for arm,n in [("direct",0)]+[(tag,k)for k in STEPS for tag in ARMS]:
        s=point(z,arm,n)
        rows.append(dict(arm=arm,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],**service(OUT/arm/str(n)),
            **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    picks=[p for p in rows if p["dev"]>=50]
    for p in rows:
        if p["step"]in (0,32) and p not in picks:picks.append(p)
    for mode in VARIANTS:
        best=max((p for p in rows if p["arm"].endswith(mode)and p["step"]!=32),key=lambda p:(p["dev"],p["stage"],-p["step"]))
        if best["dev"]>=49 and best not in picks:picks.append(best)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=rows,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate):core.main()
    else:raise SystemExit("Use --check or no arguments")
