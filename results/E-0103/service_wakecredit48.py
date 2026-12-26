"""Сопоставить оценки на старых и собственных траекториях сети с семью сдвигами."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import policy,state,TARGET,ONLINE,score
from service_postcredit48_v2 import data_of,SOURCE,BANK
from service_wake48 import OUT as WAKE
from service_lesson48 import PARAMS
from frontier_data import FOLDER
import service_compact48 as compact

from service_postwake48 import verified,OUT as FRESH,SOURCE as FRESH_WEIGHTS
OUT=HERE/"wakecredit48"
PREVIOUS="more49"
INIT=WAKE/"all7"/"0"
ONLINE_COLS=PARAMS["service"]
CHOICES=read(WAKE/"screening.json")["picks"]["all7"]
UNITS=[p["unit"]for p in CHOICES]
LR=.005
T=.025
assert FRESH_WEIGHTS==INIT
STEPS=(16,64,256)
ARMS={a+b+c:(n,g,k) for a,n in (("tied",1),("each",8)) for b,g in (("prior",0),("own",1),("joint",2)) for c,k in (("full",0),("rescue",1))}

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(INIT/"weights.pt"),reference=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_postwake48.py","service_post48.py","service_postcredit48_v2.py","service_wake48.py","service_compact48.py",
            "service_radial47.py","service_lesson48.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        bank=[digest(BANK/"0/result.json"),digest(FRESH/"result.json")],train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        prior=digest(WAKE/"screening.json"),units=UNITS,arms=ARMS,steps=STEPS,lr=LR,temperature_prepare=T,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Matched phase 176 control on unrotated original trajectories (373 wins). Compare replacing with own trajectories after activation changes in 163 (387 wins) and equal mixture. Each term uses its own original rollout, reward-after-one-switch table, and corresponding observed inputs. All three start from identical weights of all7. Compare original winning action only vs all alternative returns on won maps. Same 7 or 56 shifts, using measured first deviation score, unchanged initial logits. No assistance at evaluation. GRPO plus two controls and second seed if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def data(device):
    net=policy(INIT/"weights.pt",device).requires_grad_(False)
    result=[]
    for g,bundle in enumerate([data_of(0),verified()]):
        z,(a,b,r),rescue=bundle
        assert int(z["won"][z["step"]==0].sum())==[373,387][g]
        if g==1:assert torch.equal(net.head(z["head"].to(device)).argmax(1),a.to(device))
        x=z["head"].to(device)
        h=net.head[0](x)[:,UNITS]
        result.append(dict(x=x,q=net.head(x),h=h,w=net.head[2].weight[:,UNITS].T,prev=x[:,615:623],
                     a=a.to(device),b=b.to(device),reward=(r.to(device),rescue.to(device)),at=x[:,623]==1.))
    return result

def predict(z,theta):
    effect=torch.relu(z["h"]+z["prev"]@theta.expand(7,8).T)-torch.relu(z["h"])
    return z["q"]+effect@z["w"]

def loss(values,theta,arm):
    n,g,k=ARMS[arm]
    assert theta.shape==(7,n)
    use=values if g==2 else [values[g]]
    return -sum(score(predict(v,theta),v["a"],v["b"],v["reward"][k],temp=T)for v in use)/len(use)

@torch.no_grad()
def write(net,theta):
    net.head[0].weight[UNITS,615:623]+=theta.expand(7,8)

def check():
    torch.set_num_threads(1)
    assert len(UNITS)==len(set(UNITS))==7
    for folder in (INIT,SOURCE):
        assert read(folder/"dev-native-cpu-replay.json")["weights"]==digest(folder/"weights.pt")
    z=data("cpu")
    assert torch.allclose(z[0]["x"][z[0]["at"]],z[1]["x"][z[1]["at"]],atol=2.e-5)
    origin=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    controls=[origin.head(v["x"])for v in z]
    checks={}
    for arm,(n,g,k) in ARMS.items():
        t=torch.zeros(7,n,requires_grad=True)
        objective=loss(z,t,arm)
        objective.backward()
        assert t.grad.norm()>0 and torch.isfinite(t.grad).all()
        checks[arm]=dict(before=-float(objective.detach()),norm=float(t.grad.norm()))
    errors={}
    for n in (1,8):
        t=torch.linspace(-.11,.12,7*n).reshape(7,n)
        net=policy(INIT/"weights.pt","cpu").requires_grad_(False)
        write(net,t)
        errors[n]=[]
        for v,q in zip(z,controls,strict=True):
            actual=net.head(v["x"])
            pred=predict(v,t)
            assert torch.allclose(pred,actual,atol=2.e-5) and torch.equal(pred[v["at"]],q[v["at"]])
            assert torch.equal(actual[v["at"]],q[v["at"]])
            errors[n].append(float((pred-actual).abs().max()))
        with patch.object(window,"COLUMNS",list(range(615,623))):
            assert window.diff(state(INIT),net.state_dict())==56
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,errors=errors,first_unchanged=1920))
    print(read(OUT/"check.json"),flush=True)

def point(z,arm,n):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    origin=SOURCE if arm=="direct" else INIT
    net=policy(origin/"weights.pt","cuda").requires_grad_(False)
    if arm in ARMS:
        t=torch.zeros(7,ARMS[arm][0],device="cuda")
        with patch.object(compact,"OUT",OUT):
            value=compact.fit(arm,folder,[t],lambda theta:loss(z,theta,arm),LR,n)
        write(net,t.detach())
        for v in z:
            pred=predict(v,t.detach())
            q=net.head(v["x"])
            assert torch.allclose(q,pred,atol=2.e-5) and torch.equal(q[v["at"]],v["q"][v["at"]])
        with patch.object(window,"COLUMNS",list(range(615,623))):
            changed=window.diff(state(INIT),{k:v.cpu() for k,v in net.state_dict().items()})
        assert 0<changed<=56
        course.register(folder/"fit.json",dict(reference=digest(INIT/"weights.pt"),loss=value,coefficients=t.tolist(),changed=changed))
    s=head.evaluate(net,folder,cfg)
    if not n:assert read(folder/"dev/rides.json")==read(origin/"dev/rides.json")
    return s

def nominate():
    z=data("cuda")
    results=[]
    for arm,step in [("direct",0),("all7",0)]+[(tag,n) for n in STEPS for tag in ARMS]:
        s=point(z,arm,step)
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],
                            **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    picks=results[:2]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[2:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    skill=max(results[2:],key=lambda p:(p["stage"],p["dev"],-p["step"]))
    if skill not in picks:picks.append(skill)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>48:
            for b in ONLINE:
                for tag in dict.fromkeys((f"{OUT.name}-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
