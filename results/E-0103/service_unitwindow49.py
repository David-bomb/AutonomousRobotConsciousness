"""Сочетание порога и предела отклика, с отсечением сильных ответов и без него."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, course, digest, read, SEED
import service_unitcap49 as base

OUT=HERE/"unitwindow49"
PREVIOUS="startteacher49"
FIRST=(64,96)
LIMITS=(8,16,32,48)
KINDS=("cap","triangle")
SIMPLE=(*LIMITS,64)
ANCHOR=base.OUT


def register():
    previous=course.phase_sources(ANCHOR/"registration.json")
    assert previous["driver"]==digest(Path(base.__file__))
    assert previous["weights"]==digest(base.ACTOR/"weights.pt")
    assert previous["baseline"]==digest(base.DATA/base.TAG/"result.json")
    assert previous["train"]==digest(base.FOLDER/"train.json")
    assert previous["selection"]==digest(base.donor.OUT/"screening.json")
    assert read(ANCHOR/"complete.json")["registration"]==digest(ANCHOR/"registration.json")
    assert all(v==digest(HERE/name)for name,v in previous["code"].items())
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=previous["weights"],
        code={**previous["code"],"service_unitcap49.py":previous["driver"]},selection=previous["selection"],
        prior=digest(ANCHOR/"complete.json"),baseline=previous["baseline"],train=previous["train"],
        held=digest(base.FOLDER/"probe.json"),skills_val=digest(base.core.SKILLS/"validation.json"),
        unit=base.UNIT,neurons=base.UNITS,source=previous["source"],first=FIRST,limits=LIMITS,modes=KINDS,
        simple=SIMPLE,columns=base.core.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="After phase 218 compare a simple activation threshold, a threshold plus cap and a triangular "
        "response assembled in frozen-layer ReLUs. Set initial threshold for 64 or 96 changed train commands, "
        "then cap for 8,16,32,48 command changes on 20379 previously successful training states. Match the "
        "same counts for threshold only, include 64 as well. If a target is unattainable choose next lower "
        "stable count using train only. No command filter in simulation. Direct control and every preparation "
        "continue GRPO on 20 service columns. Second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def limits(q,a,height,peak,mode):
    d=base.DIRECTION
    gap=q.gather(1,a[:,None])[:,0].double()-q[:,d].double()
    raw=height.double()
    need=gap/base.AMP
    eligible=(a!=d)&(raw>need)
    # min(h,c)>need iff both h and c exceed need.
    # min(h,2*c-h)>need iff h>need and c>(h+need)/2.
    critical=need if mode=="cap"else (raw+need)/2
    v=critical[eligible]/peak
    assert (v>=0).all() and (v<=1.0000001).all()
    return v.clamp(0,1).sort().values


def response(h,c,mode):
    if mode=="cap":return h.clamp(max=c)
    return torch.minimum(h,2*c-h).relu()


def net_for(device,t,peak,mode,c):
    net=base.make(device,"bias",t,peak)
    if mode=="bias":return net
    h,_,last=net.head
    slots=base.UNITS[8:]
    multipliers=(-1.,)if mode=="cap"else(-2.,1.)
    for j,k in enumerate(multipliers):
        other=slots[j]
        assert not last.weight[:,other].any()
        h.weight[other]=h.weight[base.UNIT]
        h.bias[other]=h.bias[base.UNIT]-(j+1)*c
        last.weight[base.DIRECTION,other]=k*base.AMP
    return net


def choices(device,record):
    x,a,first,win,q,y,peak,thresholds=record
    def details(net):
        choice=net.head(x).argmax(1)
        return dict(protected_changes=int((a[win]!=choice[win]).sum()),total=int((a!=choice).sum()),
                    first=int((a[first]!=choice[first]).sum()))
    ctrl=base.make(device,"direct")
    yield "direct",ctrl,details(ctrl)
    for count in sorted(set(FIRST+SIMPLE)):
        for t,bound in base.midpoints(thresholds["bias"],count):
            net=net_for(device,t,peak,"bias",None)
            info=details(net)
            if info["protected_changes"]<=count:break
        else:raise ValueError(count)
        assert info["first"]==0
        if count in SIMPLE:
            yield f"bias{count}",net,dict(info,requested=count,expected=bound,strength=t,peak=peak)
        if count not in FIRST:continue
        height=base.fixed_response(y,"bias",t,peak)
        for mode in KINDS:
            edges=limits(q[win],a[win],height[win],peak,mode)
            for target in LIMITS:
                for scale,expected in base.midpoints(edges,target):
                    c=peak*scale
                    model=net_for(device,t,peak,mode,c)
                    stats=details(model)
                    if stats["protected_changes"]<=target:break
                else:raise ValueError((mode,target))
                scores=q.clone()
                scores[:,base.DIRECTION]+=base.AMP*response(height,c,mode)
                assert torch.allclose(scores,model.head(x),atol=2.e-5,rtol=0.)
                assert stats["first"]==0
                yield f"{mode}{count}to{target}",model,dict(stats,requested=target,expected=expected,
                    peak=peak,cap=c,strength=t,prior=info["protected_changes"])


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(SEED)
    q=torch.randn(4096,8,generator=g,dtype=torch.float64)
    h=torch.rand(4096,generator=g,dtype=torch.float64)*4.
    a=q.argmax(1)
    peak=float(h.max())
    for mode in KINDS:
        v=limits(q,a,h,peak,mode)
        for target in LIMITS:
            scale,count=next(base.midpoints(v,target))
            c=scale*peak
            trial=q.clone()
            trial[:,base.DIRECTION]+=base.AMP*response(h,c,mode)
            assert int((trial.argmax(1)!=a).sum())==count==target
    x,a,first,win,q,y,peak,_=base.prepare("cpu")
    logs={}
    for mode in KINDS:
        for t in (.85,.95):
            for relative in (.005,.02,.1):
                c=relative*peak
                net=net_for("cpu",t,peak,mode,c)
                expected=q.clone()
                height=base.fixed_response(y,"bias",t,peak)
                expected[:,base.DIRECTION]+=base.AMP*response(height,c,mode)
                err=float((net.head(x)-expected).abs().max())
                assert err<2.e-5 and (net.head(x[first]).argmax(1)==a[first]).all()
                logs[f"{mode}-{t}-{relative}"]=err
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),synthetic=len(h),
            anchors=int(win.sum()),cases=logs))
    print("verified",len(logs),"responses, maximum error",max(logs.values()))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(base,OUT=OUT,choices=choices),patch.multiple(base.core,OUT=OUT,PREVIOUS=PREVIOUS,
                register=register,nominate=base.nominate):
            base.core.main()
    else:raise SystemExit("Use --check or no arguments")
