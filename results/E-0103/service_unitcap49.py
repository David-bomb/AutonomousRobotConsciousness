"""Порог, амплитуда и насыщение одного нейрона при сопоставимом числе замен действий."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, course, digest, read, SEED
from service_radial47 import policy, ONLINE
from service_reludose49 import ACTOR, TAG, UNITS, DATA, bank, selection
from service_linear48 import collapse
from service_keepunit49 import UNIT, CHOICES, donor
from service_skills46_training import service
from frontier_data import FOLDER
import service_head_training as head
import service_skillshift48 as core

OUT=HERE/"unitcap49"
PREVIOUS="voterecall176"
LEVELS=(0,1,2,4,8,16,32,64)
MODES=("gain","bias","cap")
SHIFT=CHOICES["localraise"]
AMP=SHIFT["amplitude"]
DIRECTION=SHIFT["direction"]
FILES=("service_reludose49","service_linear48","service_keepunit49","service_oneunit48",
       "service_post176","service_post49","service_post48","service_skillshift48",
       "service_skills46_training","service_head_training","service_window_training",
       "service_lesson48","own_grpo_transfer","pooled_groups","objectives","night")


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        code={f+".py":digest(HERE/(f+".py")) for f in FILES},selection=digest(donor.OUT/"screening.json"),
        earlier=digest(HERE/"keepunit49/complete.json"),baseline=digest(DATA/TAG/"result.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"),unit=UNIT,neurons=UNITS,source="localraise",
        levels=LEVELS,modes=MODES,columns=core.ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Start with the same phase 176 network as in 202. Fold 16 nearly affine units to eight in "
               "all variants except the unmodified reference. Transfer phase 166 localraise, varying its "
               "gain, its activation threshold, or an upper bound via a second opposite ReLU. Fit strengths "
               "by number of changed actions on 20379 previously successful train states only. For each limit "
               "choose the matching interval midpoint or the next smaller achievable count. Check float32 "
               "commands and reduce strength if needed. No online action filters. Continue every preparation "
               "by GRPO, repeat best above 48 with reference. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def make(device,mode,t=0.,peak=0.):
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    if mode=="direct":
        return net
    spare=collapse(net,UNITS)
    assert UNIT not in UNITS and AMP>0 and len(spare)==8
    if mode=="off":
        donor.install(net,CHOICES["disabled"])
        return net
    donor.install(net,SHIFT)
    h,_,last=net.head
    if mode=="gain":
        last.weight[DIRECTION,UNIT]*=t
    elif mode=="bias":
        h.bias[UNIT]-=peak*(1.-t)
    elif mode=="cap":
        other=spare[0]
        h.weight[other]=h.weight[UNIT]
        h.bias[other]=h.bias[UNIT]-peak*t
        last.weight[DIRECTION,other]=-AMP
    else:
        assert mode=="raw"
    return net


def boundaries(q,a,y,peak,sign=DIRECTION,amp=AMP):
    assert torch.equal(a,q.argmax(1)) and y.min()>=0 and peak>0
    gap=q.gather(1,a[:,None])[:,0].double()-q[:,sign].double()
    height=y.double()
    active=(a!=sign)&(amp*height>gap)
    h=height[active]
    need=gap[active]/amp
    critical=dict(gain=need/h,bias=1.-(h-need)/peak,cap=need/peak)
    assert all(v.numel() and v.min()>=-1.e-8 and v.max()<=1.0000001 for v in critical.values())
    return {k:v.clamp(0,1).sort().values for k,v in critical.items()}


def midpoints(v,limit):
    k=min(len(v),limit)
    while k>=0:
        lo=float(v[k-1]) if k else 0.
        hi=float(v[k]) if k<len(v) else 1.
        if hi-lo>1.e-7:
            yield .5*(lo+hi),k
        k-=1
    yield 0.,0


def fixed_response(y,mode,t,peak):
    if mode=="gain":
        return y*t
    if mode=="bias":
        return (y-peak*(1.-t)).relu()
    return y.clamp(max=peak*t)


def prepare(device):
    x,a,first,win=bank(device)
    assert first.sum()==960 and win.sum()==20379
    direct=make(device,"direct")
    if device=="cpu":
        assert selection(direct,x)==UNITS
    off=make(device,"off")
    raw=make(device,"raw")
    q=off.head(x)
    y=raw.head[0](x)[:,UNIT].relu()
    assert torch.equal(q[win].argmax(1),a[win]) and not y[first].any()
    peak=float(y[win].max())
    trial=q.clone()
    trial[:,DIRECTION]+=AMP*y
    assert torch.allclose(trial,raw.head(x),atol=2.e-5,rtol=0.)
    thresholds=boundaries(q[win],a[win],y[win],peak)
    assert len(thresholds["gain"])>max(LEVELS)
    return x,a,first,win,q,y,peak,thresholds


def choices(device,record):
    x,a,first,win,q,y,peak,thresholds=record
    def details(net):
        choice=net.head(x).argmax(1)
        return dict(protected_changes=int((a[win]!=choice[win]).sum()),total=int((a!=choice).sum()),
                    first=int((a[first]!=choice[first]).sum()))
    for mode in ("direct","off","raw"):
        net=make(device,mode)
        yield mode,net,details(net)
    for mode in MODES:
        for target in LEVELS:
            for t,expected in midpoints(thresholds[mode],target):
                net=make(device,mode,t,peak)
                info=details(net)
                if info["protected_changes"]<=target:
                    break
            else:
                raise ValueError(f"No solution for {mode} at {target}")
            trial=q.clone()
            trial[:,DIRECTION]+=AMP*fixed_response(y,mode,t,peak)
            assert torch.allclose(trial,net.head(x),atol=2.e-5,rtol=0.) and info["first"]==0
            yield mode+str(target),net,dict(info,requested=target,expected=expected,strength=t,peak=peak)


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(SEED)
    q=torch.randn(4096,8,generator=g,dtype=torch.float64)
    y=torch.rand(4096,generator=g,dtype=torch.float64)*3.
    a=q.argmax(1)
    peak=float(y.max())
    for mode,steps in boundaries(q,a,y,peak).items():
        for k in LEVELS:
            t,actual=next(midpoints(steps,k))
            trial=q.clone()
            trial[:,DIRECTION]+=AMP*fixed_response(y,mode,t,peak)
            assert int((trial.argmax(1)!=a).sum())==actual==k
    x,a,first,win,q,y,peak,thresholds=prepare("cpu")
    for mode in MODES:
        net=make("cpu",mode,.4,peak)
        reference=q.clone()
        reference[:,DIRECTION]+=AMP*fixed_response(y,mode,.4,peak)
        assert torch.allclose(reference,net.head(x),atol=2.e-5,rtol=0.)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),synthetic=4096,
            anchors=int(win.sum()),eligible=len(thresholds["gain"]),tests=len(LEVELS)*len(MODES)))
    print("verified",len(LEVELS)*len(MODES),"levels",len(thresholds["gain"]),"eligible")


@torch.inference_mode()
def nominate():
    points=[]
    for arm,net,details in choices("cuda",prepare("cuda")):
        path=OUT/arm/"0"
        cfg=dict(arm=arm,budget=0,synthesis=details,registration=digest(OUT/"registration.json"))
        course.register(path/"config.json",cfg)
        s=head.evaluate(net,path,cfg)
        if arm=="direct":
            assert read(path/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        points.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=details,
            protected_changes=details["protected_changes"],**service(path),
            **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    picks={f"{OUT.name}-{p['arm']}-0":p for p in points}
    course.register(OUT/"nominations.json",dict(points=points,nominees=picks))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate):
            core.main()
    else:
        raise SystemExit("Use --check or no arguments")
