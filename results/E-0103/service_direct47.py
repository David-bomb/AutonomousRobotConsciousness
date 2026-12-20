"""Настраивать отдельные группы входных связей по измеренным исходам поездок 47."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
from service_radial47 import score,policy,basis,state,window,SOURCE
from service_credit47 import load
import service_subspace47 as common

OUT=HERE/"direct47"
PREVIOUS="compass47"
STEPS=(8,32,128)
LR=.00005
ARMS={"start":[623],"turn":list(range(615,623)),"goal":[546,547],"range":[548,550],
      "stop":[585,586],"approach":[552+7*i+c for i in base.SITES for c in (5,6)],"cnn":list(range(512,544))}
COLUMNS=sorted(sum(ARMS.values(),[]))

def design(arm):
    return ARMS[arm]

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f) for f in ("service_near47.py","service_credit47.py","service_radial47.py","service_subspace47.py")},
        base=digest(HERE/"credit47/registration.json"),bank=digest(HERE/"near47/result.json"),
        arms=ARMS,steps=STEPS,lr=LR,prepare_temperature=base.TEMP,
        train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Directly train separate input columns of the original 128-unit hidden layer. No angular constraints. Compare first command, previous command, goal displacement, public station distances, station at center, neighboring station and CNN at agent. Full train47 outcomes including alternatives on winners and reference terminal successes. Same evaluation and GRPO online as phase 138.")
    course.register(OUT/"registration.json",spec)

def update(net,x,h,cols,gain):
    return net.head[2]((h+x[:,cols]@gain.T).relu())

def verify():
    torch.set_num_threads(1)
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    assert read(SOURCE/"dev-native-cpu-replay.json")["dev"]==47
    z,data=load()
    x=z["head"]
    h=net.head[0](x)
    ref=net.head(x)
    assert torch.equal(ref.argmax(1),z["action"])
    assert len(set(COLUMNS))==len(COLUMNS) and all(0<=c<627 for c in COLUMNS)
    checks={}
    for arm,cols in ARMS.items():
        gain=torch.zeros(128,len(cols),requires_grad=True)
        opt=torch.optim.Adam([gain],lr=LR)
        q=update(net,x,h,cols,gain)
        assert torch.equal(q,ref)
        L=-score(q,*data)
        assert 0< -float(L.detach())<1
        L.backward()
        torch.nn.utils.clip_grad_norm_([gain],1.,error_if_nonfinite=True)
        opt.step()
        copy=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
        copy.head[0].weight[:,cols]+=gain.detach()
        actual=copy.head(x)
        assert torch.allclose(update(net,x,h,cols,gain),actual,atol=2.e-5)
        active=x[:,cols].abs().sum(1)>0
        assert torch.equal(actual[~active],ref[~active])
        with patch.object(window,"COLUMNS",cols):
            changed=window.diff(state(SOURCE),copy.state_dict())
        assert 0<changed<=128*len(cols)
        checks[arm]=dict(active=int(active.sum()),changed=changed)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,initial=-float(L.detach()),views=len(x)))
    print(read(OUT/"check.json"),flush=True)

def direct(arm,step,shared):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    x,h,_,data=shared
    net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
    if step:
        cols=design(arm)
        gain=torch.zeros(128,len(cols),device="cuda",requires_grad=True)
        opt=torch.optim.Adam([gain],lr=LR)
        ck=folder.parent/"state.pt"
        n=0
        if ck.exists():
            p=torch.load(ck,map_location="cuda",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            with torch.no_grad():gain.copy_(p["gain"])
            opt.load_state_dict(p["adam"])
            n=p["n"]
        assert n<=step
        while n<step:
            opt.zero_grad(set_to_none=True)
            L=-score(update(net,x,h,cols,gain),*data)
            L.backward()
            torch.nn.utils.clip_grad_norm_([gain],1.,error_if_nonfinite=True)
            opt.step()
            n+=1
        tmp=ck.with_suffix(".tmp")
        torch.save(dict(gain=gain.detach().cpu(),adam=opt.state_dict(),n=n,arm=arm,registration=cfg["registration"]),tmp)
        tmp.replace(ck)
        with torch.no_grad():
            ref=update(net,x,h,cols,gain)
            net.head[0].weight[:,cols]+=gain
            pred=net.head(x)
            assert torch.allclose(pred,ref,atol=2.e-5)
            with patch.object(window,"COLUMNS",cols):
                changed=window.diff(state(SOURCE),{k:v.cpu() for k,v in net.state_dict().items()})
            assert 0<changed<=128*len(cols)
            course.register(folder/"fit.json",dict(score=float(score(pred,*data)),changed=changed,
                saved_changes=int((pred.argmax(1)!=data[0]).sum())))
    return base.head.evaluate(net,folder,cfg)

if __name__=="__main__":
    with patch.object(common,"check",verify),patch.object(common,"train",direct):
        common.run(sys.modules[__name__])
