"""Адаптивная поправка одного нейрона при известной награде восьми первых действий."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy,ONLINE
from service_context71_v2 import ACTOR,UNIT,OUT as PROBE
from service_cellstart49 import inputs,report,FILES
from service_startdelta49 import ONLINE_COLS
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core
import service_compact48 as compact

OUT=HERE/"linearstart49"
PREVIOUS="cellstart49"
STEPS=(8,32,128)
LR=.005
TEMP=.025
LAYERS={"scalar":[],"geometry":list(range(544,552)),"visible":list(range(552,615)),"local":list(range(544,615))}
ARMS={name+str(start)+str(orientation):(name,start,orientation)
      for name in LAYERS for start in (0,1) for orientation in (1,4)}


def register():
    prior=course.phase_sources(HERE/PREVIOUS/"registration.json")
    assert prior["driver"]==digest(HERE/"service_cellstart49.py")
    assert prior["probe"]==digest(PROBE/"result.json")and prior["unit"]==UNIT
    assert prior["weights"]==digest(ACTOR/"weights.pt")
    assert prior["train"]==digest(FOLDER/"train.json") and prior["held"]==digest(FOLDER/"probe.json")
    assert prior["skills_val"]==digest(core.SKILLS/"validation.json")
    assert all(v==digest(HERE/k)for k,v in prior["code"].items())
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=prior["weights"],
        code={f+".py":digest(HERE/(f+".py"))for f in (*FILES,"service_cellstart49","service_compact48")},
        source=digest(HERE/PREVIOUS/"registration.json"),initial=prior["initial"],probe=prior["probe"],
        train=prior["train"],held=prior["held"],skills_val=prior["skills_val"],unit=UNIT,
        layers=LAYERS,arms=ARMS,steps=STEPS,lr=LR,temperature=TEMP,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same phase 170 minus100 actor as in 212 and 228, no compression. Change the initial response "
        "of unit 71 by a learned offset alone, plus a linear map of geometry and service distances, the visible "
        "window, or both. Compare initial offsets 0 and 1, same 768 training parents with 1 or 4 rotations. "
        "Adam maximizes exact expected reward of first actions followed by the frozen original actor. On later "
        "states offset weights to guarantee no increase in preactivation and check equality of all logits on "
        "41981 later views. Check actual greedy routes independently. Continue 32 steps, direct, +1, all >=50 "
        "and the best other >=49 per feature group. GRPO only on column 623. Second seed above 48. Stop at 50.")
    course.register(OUT/"registration.json",spec)


def data(device):
    z=inputs(device)
    z["train"]={1:z["fit"]&z["native"],4:z["fit"]}
    z["v"]={name:z["x"][:,cols]for name,cols in LAYERS.items()}
    for key,v in z["v"].items():
        if v.numel():assert float(v.abs().max())<=1.
    return z


def predict(z,arm,d):
    name,start,orient=ARMS[arm]
    h=z["h"]
    shift=d[-1]+start
    if len(d)>1:shift=shift+z["v"][name]@d[:-1]
    return z["q"]+((h+shift).relu()-h.relu())[:,None]*z["w"]


def loss(z,arm,d):
    keep=z["train"][ARMS[arm][2]]
    q=predict(z,arm,d)[keep]
    return -((q/TEMP).softmax(1)*z["r"][keep]).sum(1).mean()


@torch.no_grad()
def network(z,arm,d):
    name,start,orient=ARMS[arm]
    net=policy(ACTOR/"weights.pt",z["x"].device).requires_grad_(False)
    first=net.head[0]
    old=first.weight.clone()
    guard=0.
    if len(d)>1:
        # All local inputs have absolute value <= 1. Subtraction is canceled at the initial observation.
        guard=1.+float(d[:-1].abs().sum())
        first.weight[UNIT,LAYERS[name]]+=d[:-1]
        first.bias[UNIT]-=guard
    first.weight[UNIT,623]+=guard+start+d[-1]
    assert torch.equal(net.head(z["later"]),z["ref"])
    assert torch.all(first(z["later"])[:,UNIT]<0.)
    q=net.head(z["x"])
    error=float((q-predict(z,arm,d)).abs().max())
    assert error<2.e-5
    changed=int((first.weight!=old).sum())+int(guard>0)
    return net,dict(after=report(z,q),changed=changed,error=error,guard=guard)


def check():
    torch.set_num_threads(1)
    z=data("cpu")
    logs={}
    for arm,(name,start,n)in ARMS.items():
        d=z["x"].new_zeros(len(LAYERS[name])+1,requires_grad=True)
        objective=loss(z,arm,d)
        objective.backward()
        assert -1.<objective<0. and torch.isfinite(d.grad).all() and d.grad.norm()>0
        test=-.0005*d.grad/d.grad.norm()
        after=loss(z,arm,test)
        assert after<objective
        net,details=network(z,arm,test)
        assert details["changed"]>0
        keep=z["train"][n]
        q=net.head(z["x"])[keep].double()
        weights=((q-q.amax(1,keepdim=True))/TEMP).exp()
        actual=(weights*z["r"][keep]).sum(1)/weights.sum(1)
        assert abs(float(actual.mean()+after))<2.e-6
        logs[arm]=dict(before=float(objective.detach()),after=float(after),error=details["error"],
            n=int(keep.sum()),gradient=float(d.grad.norm()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=logs,later=len(z["later"])))
    print("verified",len(logs),logs["scalar01"],logs["local14"])


def point(z,arm,n):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    key=arm if n else ("scalar01"if arm=="direct"else "scalar11")
    d=z["x"].new_zeros(len(LAYERS[ARMS[key][0]])+1)
    if n:
        with patch.object(compact,"OUT",OUT):
            value=compact.fit(arm,folder,[d],lambda param:loss(z,arm,param),LR,n)
    net,details=network(z,key,d.detach())
    if n:
        assert details["changed"]>0
        course.register(folder/"fit.json",dict(loss=value,**details))
    course.register(folder/"predicted.json",details)
    s=head.evaluate(net,folder,cfg)
    if arm=="direct":assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
    return s


def nominate():
    z=data("cuda")
    points=[]
    for arm,n in [("direct",0),("bias",0)]+[(tag,k)for k in STEPS for tag in ARMS]:
        s=point(z,arm,n)
        folder=OUT/arm/str(n)
        points.append(dict(arm=arm,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],
            details=read(folder/"predicted.json"),**service(folder),
            **{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    picks=[p for p in points if p["dev"]>=50]
    for p in points:
        if p["step"]in (0,32) and p not in picks:picks.append(p)
    for name in LAYERS:
        best=max((p for p in points if p["arm"].startswith(name)and p["step"]!=32),
                 key=lambda p:(p["dev"],p["stage"],-p["step"]))
        if best["dev"]>=49 and best not in picks:picks.append(best)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate,ONLINE_COLS=ONLINE_COLS):
            core.main()
    else:raise SystemExit("Use --check or no arguments")
