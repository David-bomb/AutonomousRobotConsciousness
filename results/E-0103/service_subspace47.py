"""Общая проверка и запуск малых поправок в первом слое головы Navigator."""
from unittest.mock import patch
import sys
import torch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
from service_radial47 import basis,policy,SOURCE,train,window,state,head,ONLINE,TARGET,restrict

def run(cfg):
    global OUT,ARMS,COLUMNS,design,register,load,STEPS,SCORE,PREVIOUS
    OUT,ARMS,COLUMNS,design,register,load,STEPS,SCORE,PREVIOUS=(
        cfg.OUT,cfg.ARMS,cfg.COLUMNS,cfg.design,cfg.register,cfg.load,cfg.STEPS,cfg.score,cfg.PREVIOUS)
    with patch.multiple(base,OUT=OUT,ARMS=ARMS,COLUMNS=COLUMNS,design=design,score=SCORE,LR=cfg.LR):
        if sys.argv[1:]==["--check"]:check()
        elif not sys.argv[1:]:main()
        else: raise SystemExit("Use --check or no arguments")

def check():
    torch.set_num_threads(1)
    z,data=load()
    x=z["head"]
    net=base.policy(base.SOURCE/"weights.pt","cpu").requires_grad_(False)
    h,project=base.basis(net,x)
    assert len(set(COLUMNS))==len(COLUMNS) and all(0<=c<627 for c in COLUMNS)
    assert read(base.SOURCE/"dev-native-cpu-replay.json")["dev"]==47
    for k,v in base.state(base.TEACHER).items():
        if k.startswith("layers."):assert torch.equal(v,net.state_dict()[k])
    original=net.head(x)
    checks={}
    for arm,k in ARMS.items():
        idx=design(arm)
        assert idx.shape==(8,len(COLUMNS),k) and torch.isfinite(idx).all()
        assert torch.linalg.matrix_rank(idx.reshape(-1,k).double(),atol=1.e-5)==k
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
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys((f"{OUT.name}-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))
