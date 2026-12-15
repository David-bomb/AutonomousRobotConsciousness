"""Симметрии направлений в окне. Подготовка и онлайн-протокол фазы 138."""
from pathlib import Path
from unittest.mock import patch
import sys
import torch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base

OUT=HERE/"symmetry47"
TYPES=("wall","fuel","repair")
SETS={"angle":5,"signed":8,"grid":10,"turn":16,"axis":32,"free":64}
ARMS={name:3*n for name,n in SETS.items()}
COLUMNS=[552+7*i+c for c in (1,5,6) for i in base.SITES]

def design(arm):
    v=torch.tensor([m.value for m in base.MOVES],dtype=torch.float64)
    angle=(torch.atan2(v[:,1],v[:,0])*4/torch.pi).round().long()%8
    assert len(torch.unique(angle))==8
    turn=(angle[:,None]-angle[None,:])%8
    dist=torch.minimum(turn,8-turn)
    index={"angle":dist,"signed":turn,"grid":dist+5*(angle[None,:]%2),
           "turn":turn+8*(angle[None,:]%2),"axis":turn+8*(angle[None,:]%4),
           "free":turn+8*angle[None,:]}[arm]
    assert len(index.unique())==SETS[arm]
    a=torch.cat([index+g*SETS[arm] for g in range(3)],dim=1)
    return torch.nn.functional.one_hot(a,ARMS[arm]).float()

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(base.SOURCE/"weights.pt"),
        code=digest(HERE/"service_radial47.py"),base=digest(HERE/"radial47/registration.json"),
        check=digest(HERE/"radial47/check.json"),symbols=TYPES,arms=ARMS,steps=base.STEPS,lr=base.LR,prepare_temperature=base.TEMP,
        teacher=digest(base.TEACHER/"weights.pt"),train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Same preparation, prefix objective, selection and online GRPO as phase 138. Compare 5 unsigned vs 8 signed angles, then separate axial/diagonal sites for both. Also test separate axes and full direction dependence. Learn distinct coefficients for every type (# F R).")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    z,data=base.load()
    x=z["head"]
    net=base.policy(base.SOURCE/"weights.pt","cpu").requires_grad_(False)
    h,project=base.basis(net,x)
    assert len(set(COLUMNS))==24 and sorted(base.SITES)==[0,1,2,3,5,6,7,8]
    assert read(base.SOURCE/"dev-native-cpu-replay.json")["dev"]==47
    for k,v in base.state(base.TEACHER).items():
        if k.startswith("layers."):assert torch.equal(v,net.state_dict()[k])
    original=net.head(x)
    checks={}
    for arm,k in ARMS.items():
        idx=design(arm)
        assert torch.all(idx.sum(-1)==1) and torch.all(idx.sum((0,1))>0)
        gain=torch.zeros(k,requires_grad=True)
        opt=torch.optim.Adam([gain],lr=base.LR)
        q=base.change(x,h,net,base.delta_from(project,idx,gain))
        assert torch.allclose(q,original,atol=2.e-5)
        loss=-base.score(q,*data)
        assert 0< -float(loss.detach())<1
        loss.backward()
        opt.step()
        delta=base.delta_from(project,idx,gain.detach())
        copy=base.policy(base.SOURCE/"weights.pt","cpu").requires_grad_(False)
        copy.head[0].weight[:,COLUMNS]+=delta
        pred=copy.head(x)
        assert torch.allclose(base.change(x,h,net,delta),pred,atol=1.e-5)
        with patch.object(base.window,"COLUMNS",COLUMNS):
            checks[arm]=base.window.diff(base.state(base.SOURCE),copy.state_dict())
        assert 0<checks[arm]<=128*len(COLUMNS)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=checks,views=len(x),
        initial=float(-loss.detach()),folded=True,all_unselected_columns_unchanged=True))
    print(read(OUT/"check.json"),flush=True)

from service_radial47 import load,basis,policy,SOURCE,train,window,state,STEPS,head,ONLINE,TARGET,restrict

def nominate():
    z,data=load()
    x=z["head"]
    h,project=basis(policy(SOURCE/"weights.pt","cpu"),x)
    shared=(x.cuda(),h.cuda(),project.cuda(),tuple(t.cuda() for t in data))
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=train(arm,step,shared)
        folder=OUT/arm/str(step)
        with patch.object(window,"COLUMNS",COLUMNS):changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'symmetry47-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"radial47/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with restrict():
        if not (OUT/"nominations.json").exists():nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>47:
            for b in ONLINE:
                for tag in dict.fromkeys(("symmetry47-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    with patch.multiple(base,OUT=OUT,ARMS=ARMS,COLUMNS=COLUMNS,design=design):
        if sys.argv[1:]==["--check"]:check()
        elif not sys.argv[1:]:main()
        else: raise SystemExit("Use --check or no arguments")
