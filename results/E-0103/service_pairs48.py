"""Взвешенное парное ранжирование по проверенным возвратам команд на train."""
from pathlib import Path
import math
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
import service_subspace47 as common
from service_radial47 import policy,basis,state,window
from service_symmetry47 import design as symmetry,COLUMNS
from service_postcredit48_v2 import load,SOURCE,BANK
from service_lesson48 import PARAMS
from service_post48 import mask

OUT=HERE/"pairs48"
PREVIOUS="peerfit48b"
TEMP=.1
ARMS={f"{kind}{n}":15 for n in (10,50,999) for kind in ("pair","parent")}
STEPS=(8,32,128)
LR=.001

def design(arm):
    assert arm in ARMS
    return symmetry("angle")

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_start48.py","service_post48.py","service_symmetry47.py","service_radial47.py",
             "service_subspace47.py","service_lesson48.py","service_postcredit48_v2.py","service_head_training.py","service_window_training.py",
             "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        base=digest(HERE/"postcredit48b/registration.json"),bank=digest(BANK/"0/result.json"),summary=digest(BANK/"original-pairs.json"),
        arms=ARMS,steps=STEPS,lr=LR,prepare_temperature=TEMP,train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Only pairs with distinct binary outcomes. Maximize average log sigmoid of successful versus unsuccessful logit difference at T=0.1. Weight by actual reward and compare per alternative vs per parent normalization. Restrict to measured deviations within 0.1, 0.5 or all. Same online GRPO, sampling and nominations as 159. Repeat best vs direct if >=48. Verify cutoff 50.")
    course.register(OUT/"registration.json",spec)

def score(q,a,row,success,failure,w):
    return (torch.nn.functional.logsigmoid((q[row,success]-q[row,failure])/TEMP)*w).sum()

def pairs(z,data,n,normalize):
    a,_,reward=data
    seen=torch.from_numpy(mask({k:v.numpy()for k,v in z.items() if k in ("q","step","action")}))
    gap=z["q"].max(1,keepdim=True).values-z["q"]
    allowed=seen if n==999 else seen&(gap<=n/100)
    idx=z["index"]
    i=torch.arange(len(a))
    orig=reward.new_zeros(960)
    orig.scatter_add_(0,idx,reward[i,a])
    assert (orig>0).sum()==373
    keep=allowed&((orig[idx,None]>0)!=(reward>0))
    row,alt=torch.where(keep)
    passed=reward[row,alt]>0
    success=torch.where(passed,alt,a[row])
    failure=torch.where(passed,a[row],alt)
    parent=idx[row]
    w=torch.maximum(orig[parent],reward[row,alt])
    assert (w>=.85).all() and (w<=1).all()
    if normalize:w=w/torch.bincount(parent,minlength=960)[parent]
    return a,row,success,failure,w.double()/w.double().sum()

def configs():
    z,data=load()
    return {f"{kind}{n}":(z,pairs(z,data,n,kind=="parent")) for n in (10,50,999) for kind in ("pair","parent")}

def verify():
    torch.set_num_threads(1)
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    conditions=configs()
    checks={}
    for arm in ARMS:
        z,data=conditions[arm]
        a,row,yes,no,w=data
        assert torch.all(yes!=no) and torch.all(w>0) and abs(w.sum().item()-1)<1.e-9
        n=int(arm.replace("pair","").replace("parent",""))
        nums=read(BANK/"original-pairs.json")["rows"][str(999.0 if n==999 else n/100)]
        assert len(row)==nums[0][0]+nums[1][0]
        assert int((a[row]==no).sum())==nums[0][0]
        assert int((a[row]==yes).sum())==nums[1][0]
        assert abs(float(score(torch.zeros_like(z["q"]),*data))+math.log(2))<1.e-6
        q0=torch.zeros(1,8,requires_grad=True)
        objective=score(q0,torch.tensor([0]),torch.tensor([0]),torch.tensor([2]),torch.tensor([4]),torch.ones(1))
        grad=torch.autograd.grad(objective,q0)[0]
        assert grad[0,2]==.5/TEMP and grad[0,4]==-.5/TEMP and int(grad.count_nonzero())==2
        x=z["head"]
        h,proj=basis(net,x)
        gain=torch.zeros(15,requires_grad=True)
        opt=torch.optim.Adam([gain],lr=LR)
        idx=design(arm)
        q=base.change(x,h,net,base.delta_from(proj,idx,gain))
        assert torch.equal(q.argmax(1),z["action"])
        L=-score(q,*data)
        assert 0< float(L.detach())<100
        L.backward()
        torch.nn.utils.clip_grad_norm_([gain],1.,error_if_nonfinite=True)
        opt.step()
        delta=base.delta_from(proj,idx,gain.detach())
        copy=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
        copy.head[0].weight[:,COLUMNS]+=delta
        assert torch.allclose(base.change(x,h,net,delta),copy.head(x),atol=2.e-5)
        with patch.object(window,"COLUMNS",COLUMNS):
            changed=window.diff(state(SOURCE),copy.state_dict())
        assert 0<changed<=128*len(COLUMNS)
        checks[arm]=dict(pairs=len(row),parents=int(z["index"][row].unique().numel()),initial=float(L.detach()),changed=changed)
    assert "pair10" in conditions
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,folded=True,gradients=True))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    conditions=configs()
    z=conditions["pair10"][0]
    net=policy(SOURCE/"weights.pt","cpu")
    x=z["head"]
    h,project=basis(net,x)
    x,h,project=x.cuda(),h.cuda(),project.cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        kind=arm if step else "pair10"
        data=conditions[kind][1]
        s=base.train(arm,step,(x,h,project,tuple(q.cuda()for q in data)))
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

if __name__=="__main__":
    with patch.object(base,"SOURCE",SOURCE),patch.object(common,"SOURCE",SOURCE),patch.object(base,"ONLINE_COLS",PARAMS["service"]),patch.object(common,"check",verify),patch.object(common,"nominate",nominate):
        common.run(sys.modules[__name__])
