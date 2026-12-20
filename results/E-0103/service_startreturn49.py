"""Оптимизировать перенос первого хода по измеренным возвратам восьми команд на train."""
from pathlib import Path
from unittest.mock import patch
import torch

from protocol import HERE, SEED, digest, course, read
from frontier_data import FOLDER
from service_radial47 import ONLINE
from service_start176_d4 import OUT as BANK, verified
from service_startbasis49 import (ACTOR, TEACHER, UNITS, ONLINE_COLS, COLUMNS, SOURCES, PRIOR, data,
    materialize, prove, same_ride, service, head, core, dispatch)
import service_compact48 as compact

OUT=HERE/"startreturn49"
PREVIOUS="startrank49"
LEVELS=(0,75,100)
SIZES=(1,8)
TEMPS={"low":.025,"high":.10}
STEPS=(4,16,64)
LR=.00025
ARMS={f"init{i}{k}d{n}":(i,k,n)for i in LEVELS for k in TEMPS for n in SIZES}
CONTROLS={"blank":0,"local75":75,"local100":100}


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        teacher=digest(TEACHER/"weights.pt"),code={f+".py":digest(HERE/(f+".py")) for f in
        (*SOURCES,"service_startdelta49","service_startbasis49","service_start176_d4","service_compact48")},
        earlier=digest(PRIOR/"solution.json"),rewards=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),
        held=digest(FOLDER/"probe.json"),skills_val=digest(core.SKILLS/"validation.json"),steps=STEPS,lr=LR,
        units=UNITS,columns_prepare=COLUMNS,columns=ONLINE_COLS,temperatures=TEMPS,orientation_counts=SIZES,
        arms=ARMS,controls=CONTROLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Learn the 71 by 8 projection through measured train returns of each first action followed by "
        "frozen 176, starting at zero, or at 75 and 100 percent local projection from 215. Compare on "
        "768 native train and all eight orientations of those same parents at .025 and .10. Later states "
        "retain folded response and no corrections. Compare direct 176, blank and exact 215 transfers; "
        "send all controls, all 16-step points, best other per origin >=49 and all >=50 to GRPO on column "
        "623 only. Repeat above 48 with reference and stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def inputs(device):
    prior,x,q,r=verified()
    z=prior if device=="cpu" else data(device)
    x,q,r=x.to(device),q.to(device),r.to(device)
    fold=materialize(z,{},"fold",0.)
    h=fold.head(x)
    assert torch.equal(h.argmax(1)[::8],z["a"])
    assert torch.equal(r[::8],z["r"]) and torch.equal(x[::8,COLUMNS],z["x"][:,COLUMNS])
    assert (x[:,623]==1).all() and (x[:,COLUMNS].abs()<=1).all()
    assert torch.allclose(z["actor"].head(x),q,atol=2.e-5,rtol=0.)
    idx=torch.arange(len(x),device=device)
    keep=(idx//8)%5!=0
    use={n:torch.where(keep&(idx%8<n))[0]for n in SIZES}
    assert [len(use[n])for n in SIZES]==[768,6144]
    seed=x.new_tensor(read(PRIOR/"solution.json")["coefs"]["local"])
    z.update(mx=x,mh=h,mr=r,local=x[:,COLUMNS],ref=seed,use=use)
    return z


def expected(z,tag,w):
    _,key,n=ARMS[tag]
    i=z["use"][n]
    q=z["mh"][i]+z["local"][i]@w
    return -((q/TEMPS[key]).softmax(1)*z["mr"][i]).sum(1).mean()


def rendered(z,w):
    net,details=prove(z,w,1.)
    a=net.head(z["mx"])
    b=z["mh"]+z["local"]@w
    assert torch.allclose(a-a.mean(1,keepdim=True),b-b.mean(1,keepdim=True),atol=2.e-5,rtol=0.)
    assert (net.head[0](z["mx"])[:,list(UNITS[8:])]>0).all()
    return net,details


def check():
    torch.set_num_threads(1)
    z=inputs("cpu")
    logs={}
    for arm,(strength,key,n)in ARMS.items():
        w=(z["ref"]*(strength/100)).requires_grad_(True)
        v=expected(z,arm,w)
        v.backward()
        assert -1.<v<0 and torch.isfinite(w.grad).all() and w.grad.norm()>0
        test=w.detach()-.0001*w.grad/w.grad.norm()
        assert expected(z,arm,test)<v
        net,details=rendered(z,w.detach())
        i=z["use"][n]
        a=net.head(z["mx"])[i].double()
        weights=((a-a.amax(1,keepdim=True))/TEMPS[key]).exp()
        reward=(weights*z["mr"][i]).sum(1)/weights.sum(1)
        assert abs(float(reward.mean()+v.detach()))<2.e-6
        logs[arm]=dict(before=float(v.detach()),pairs=len(i),gradient=float(w.grad.norm()),later=details["later_diff"])
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=logs,later=len(z["later"])))
    print("verified",len(logs),logs["init75lowd1"],logs["init100highd8"])


def point(z,arm,n):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    if arm=="direct":
        net=z["actor"]
    else:
        init=ARMS[arm][0]if n else CONTROLS[arm]
        w=z["ref"]*(init/100)
        if n:
            with patch.object(compact,"OUT",OUT):
                loss=compact.fit(arm,folder,[w],lambda a:expected(z,arm,a),LR,n)
            diff=(w.detach()-z["ref"]*(init/100)).abs()
            assert 0<diff.amax()<.04
            course.register(folder/"fit.json",dict(loss=loss,changed=int(diff.count_nonzero()),coefs=w.detach().tolist()))
        net,details=rendered(z,w.detach())
        course.register(folder/"first.json",details)
    s=head.evaluate(net,folder,cfg)
    if not n:
        same_ride(folder,ACTOR if arm in ("direct","blank")else PRIOR/arm/"0")
    return s


def nominate():
    z=inputs("cuda")
    points=[]
    for arm,n in [(k,0)for k in ["direct",*CONTROLS]]+[(tag,k)for k in STEPS for tag in ARMS]:
        s=point(z,arm,n)
        folder=OUT/arm/str(n)
        points.append(dict(arm=arm,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],
            **service(folder),**{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    picks=[p for p in points if p["dev"]>=50]
    for p in points:
        if p["step"]in (0,16)and p not in picks:picks.append(p)
    for i in LEVELS:
        best=max((p for p in points if p["step"]in(4,64)and ARMS[p["arm"]][0]==i),
                 key=lambda p:(p["dev"],p["stage"],-p["step"]))
        if best["dev"]>=49 and best not in picks:picks.append(best)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))


if __name__=="__main__":
    dispatch(OUT,PREVIOUS,register,nominate,check)
