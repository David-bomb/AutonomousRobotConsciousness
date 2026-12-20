"""Оптимизировать ожидаемую награду первого действия на восьми ориентациях train."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy,ONLINE
from service_start176_d4 import ACTOR,OUT as BANK,verified
from service_startdelta49 import ONLINE_COLS
from service_wakefirst48 import stats
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core
import service_compact48 as compact

OUT=HERE/"startexpect49"
PREVIOUS="startproof49"
STEPS=(8,32,128)
LR=.005
GROUPS={"first":list(head.UNITS),"all":list(range(128))}
TEMPS={"low":.025,"high":.10}
ORIENTATIONS=(1,4,8)
ARMS={layer+tag+str(n):(layer,t,n)for layer in GROUPS for tag,t in TEMPS.items()for n in ORIENTATIONS}
FILES=("service_start176_d4","service_start49","service_startdelta49","service_firstgreedy48",
       "service_wakefirst48","service_head_training","service_skills46_training","service_compact48",
       "service_skillshift48","service_window_training","service_radial47","own_grpo_transfer",
       "pooled_groups","objectives","night")


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        code={f+".py":digest(HERE/(f+".py"))for f in FILES},initial=digest(BANK/"result.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),skills_val=digest(core.SKILLS/"validation.json"),
        groups=GROUPS,temperatures=TEMPS,orientations=ORIENTATIONS,arms=ARMS,steps=STEPS,lr=LR,
        columns=ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Native train parent index % 5 nonzero only. From frozen phase 176, compare 1 original, 4 rotations, "
        "8 rotations/reflections on those same 768 parents. Exact expected reward of a stochastic first command "
        "using actual measured continuation by the original agent in that orientation. Only column 623 of the first "
        "head layer can change, so the complete continuation is invariant. Compare the 16 early units vs all 128 "
        "with two training temperatures. No augmentation nor stochastic decision in greedy evaluation. Continue "
        "every 32-step candidate, direct, best alternative >=49 per orientation count and every >=50 via GRPO "
        "on column 623 only. Repeat above 48 with reference and stop on verified 50.")
    course.register(OUT/"registration.json",spec)


def data(device):
    prior,x,q,r=verified()
    x,q,r=x.to(device),q.to(device),r.to(device)
    model=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    h=model.head[0](x)
    check=model.head[2](h.relu())
    assert torch.allclose(check,q,atol=2.e-5,rtol=0.) and torch.equal(check.argmax(1),q.argmax(1))
    idx=torch.arange(len(x),device=device)
    a=q.argmax(1)
    fit=(idx//8)%5!=0
    base=r[idx,a]
    assert int(((base>0)&fit&(idx%8==0)).sum())==313
    assert int(((base>0)&~fit&(idx%8==0)).sum())==76
    train={n:torch.where(fit&(idx%8<n))[0]for n in ORIENTATIONS}
    assert [len(train[n]) for n in ORIENTATIONS]==[768,3072,6144]
    assert len(set(GROUPS["first"]))==16
    return dict(x=x,h=h,net=model,q=check,r=r,a=a,base=base,fit=fit,train=train,
        names={k:torch.tensor(group,device=device) for k,group in GROUPS.items()},
        later=prior["later"].to(device),laterq=prior["laterq"].to(device))


def predict(z,layer,d):
    delta=z["h"].new_zeros(128).scatter(0,z["names"][layer],d)
    return z["net"].head[2]((z["h"]+delta[None]).relu())


def loss(z,tag,d):
    layer,t,n=ARMS[tag]
    i=z["train"][n]
    q=predict(z,layer,d)[i]
    return -((q/t).softmax(1)*z["r"][i]).sum(1).mean()


@torch.no_grad()
def network(z,tag,d):
    net=policy(ACTOR/"weights.pt",z["x"].device).requires_grad_(False)
    if tag in ARMS:
        layer=ARMS[tag][0]
        net.head[0].weight[z["names"][layer],623]+=d
        pred=predict(z,layer,d)
        assert torch.allclose(net.head(z["x"]),pred,atol=2.e-5,rtol=0.)
    assert (z["later"][:,623]==0).all()
    assert torch.equal(net.head(z["later"]),z["net"].head(z["later"]))
    return net


def assess(z,net):
    idx=torch.arange(len(z["x"]),device=z["x"].device)
    q=net.head(z["x"])
    return {f"{g}-{name}":stats(z,q[None],((idx%8)==g)&keep)[0].tolist()
            for g in range(8)for name,keep in (("fit",z["fit"]),("unused",~z["fit"]))}


def check():
    torch.set_num_threads(1)
    z=data("cpu")
    logs={}
    for arm,(layer,t,n) in ARMS.items():
        d=z["x"].new_zeros(len(GROUPS[layer]),requires_grad=True)
        value=loss(z,arm,d)
        value.backward()
        assert -1<value<0 and torch.isfinite(d.grad).all() and d.grad.norm()>0
        test=-.0002*d.grad/d.grad.norm()
        updated=loss(z,arm,test)
        assert updated<value
        net=network(z,arm,test)
        # Re-evaluate the formula with normalized probabilities computed independently in float64.
        q=net.head(z["x"])[z["train"][n]].double()
        weights=((q-q.amax(1,keepdim=True))/t).exp()
        reward=(weights*z["r"][z["train"][n]]).sum(1)/weights.sum(1)
        assert abs(float(reward.mean()+updated))<2.e-6
        logs[arm]=dict(before=float(value.detach()),after=float(updated),rows=len(q),gradient=float(d.grad.norm()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=logs,first=len(z["x"]),
        later=len(z["later"]),baseline=assess(z,z["net"])))
    print("verified",len(logs),logs["firstlow1"],logs["allhigh8"])


def point(z,arm,n):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    if n:
        d=z["x"].new_zeros(len(GROUPS[ARMS[arm][0]]))
        with patch.object(compact,"OUT",OUT):
            value=compact.fit(arm,folder,[d],lambda param:loss(z,arm,param),LR,n)
        net=network(z,arm,d.detach())
        changed=int((net.head[0].weight!=z["net"].head[0].weight).sum())
        assert 0<changed<=len(d)
        course.register(folder/"fit.json",dict(loss=value,changed=changed,after=assess(z,net)))
    else:net=network(z,arm,None)
    course.register(folder/"first.json",assess(z,net))
    s=head.evaluate(net,folder,cfg)
    if arm=="direct":assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
    return s


def nominate():
    z=data("cuda")
    points=[]
    for arm,n in [("direct",0)]+[(tag,k)for k in STEPS for tag in ARMS]:
        s=point(z,arm,n)
        folder=OUT/arm/str(n)
        points.append(dict(arm=arm,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],
            details=read(folder/"first.json"),**service(folder),
            **{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    picks=[p for p in points if p["dev"]>=50]
    for p in points:
        if p["step"]in (0,32) and p not in picks:picks.append(p)
    for count in ORIENTATIONS:
        best=max((p for p in points if p["arm"].endswith(str(count))and p["step"]!=32),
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
