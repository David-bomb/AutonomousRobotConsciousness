"""Сопоставить последовательное и перемежающее обучение решениям с одним и двумя изменениями."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import policy,state,TARGET,ONLINE
from service_postcredit48_v2 import load,SOURCE,BANK
from service_lesson48 import PARAMS
from frontier_data import FOLDER

from service_postskills48 import OUT as TRIAL
from service_skilltapes48 import OUT as EXAMPLES,verify
from service_skills46_training import service
from service_extra46 import BANK as SKILLS
from service_detour48 import gap
import service_compact48 as compact

import service_skillshift48 as previous
from service_twotapes48 import OUT as EXTENDED,verify as extended
OUT=HERE/"skillorder48"
PREVIOUS="cnnmove48"
STEPS=(64,128,256)
HALF=128
LR=.00025
INPUT=list(range(544,627))
ONLINE_COLS=PARAMS["service"]
ARMS={layer+which:(layer,which) for layer in ("local","out")for which in ("single","advance","alternate","reverse")}
PRESERVE=(10.,80.)
MODE="close"

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_skillshift48.py","service_twotapes48.py","service_post48.py","service_postcredit48_v2.py","service_postskills48.py","service_skilltapes48.py",
            "service_compact48.py","service_detour48.py","service_skills46_training.py","service_extra46.py","service_head_training.py",
            "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        native=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills=digest(SKILLS/"train.json"),skills_val=digest(SKILLS/"validation.json"),targets=digest(EXAMPLES/MODE/"result.json"),
        extra=digest(EXTENDED/"result.json"),first_phase=digest(previous.OUT/"registration.json"),switch=HALF,
        alternatives=digest(TRIAL/"result.json"),arms=ARMS,steps=STEPS,lr=LR,margin=.025,protect=PRESERVE,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same preparation, original weights, layers and evaluations as phase 177. Compare repeating single-change maps throughout (single) to advancing after 128 updates to double-change maps (advance), the reverse order, and alternating after each update. For double-change batches use all retained double-change tapes with an equal mean over the two decision sites, preserve every other step and all native winning actions. For single-change use the original all condition from 177. The three two-part schedules see exactly 128 updates of each kind with unbroken Adam, sharing the initial parameters. Choose on held mandatory/160,total/200,native/40,earlier per arm and best dev/stage/earlier. Regular service-column GRPO. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def double_data(device):
    raw=extended()
    sample={k:v[raw["amount"]==2]for k,v in raw.items()}
    z,_=load()
    won=z["won"]>0
    net=policy(SOURCE/"weights.pt",device).requires_grad_(False)
    x=torch.cat([sample["head"],z["head"][won]]).to(device)
    a=torch.cat([sample["action"],z["action"][won]]).to(device)
    h=net.head[0](x)
    w=net.head[2].weight
    bias=net.head[2].bias
    q=net.head(x)
    change=sample["change"]>0
    pick=change&(sample["group"]<4)
    seen=(sample["seen"]>0)
    near=(sample["near"]>0)
    assert not (near&~seen).any()
    assert int(pick.sum())==2*read(EXTENDED/"result.json")["counts"]["accepted"]and int(won.sum())==19039
    k=len(change)
    assert torch.equal((q.argmax(1)!=a).cpu(),torch.cat([change,torch.zeros(int(won.sum()),dtype=torch.bool)]))
    choices=dict(all=pick)
    assert all(t.any()for t in choices.values())
    margin=(gap(q,a)*.5).clamp(min=.005,max=.05)
    margin[:k][change.to(device)]=.025
    return dict(x=x,a=a,h=h,w=w,bias=bias,q=q,local=x[:,INPUT].contiguous(),target=margin,
        k=k,plain=(~change).to(device),masks={n:t.to(device)for n,t in choices.items()},changes=change.to(device))

def params(z,layer):
    return z["x"].new_zeros((128,len(INPUT))if layer=="local"else(8,128))

def predict(z,layer,delta):
    if layer=="local":return (z["h"]+z["local"]@delta.T).relu()@z["w"].T+z["bias"]
    return z["h"].relu()@(z["w"]+delta).T+z["bias"]

def loss(z,delta,layer):
    which="all"
    q=predict(z,layer,delta)
    risk=(z["target"]-gap(q,z["a"])).relu().square()
    k=z["k"]
    return risk[:k][z["masks"][which]].mean()+PRESERVE[0]*risk[:k][z["plain"]].mean()+PRESERVE[1]*risk[k:].mean()

@torch.no_grad()
def write(net,layer,delta):
    if layer=="local":net.head[0].weight[:,INPUT]+=delta
    else:net.head[2].weight+=delta
    reference=state(SOURCE)
    count=0
    for name,w in net.state_dict().items():
        diff=w.cpu()!=reference[name].cpu()
        count+=int(diff.sum())
        if layer=="local" and name=="head.0.weight":diff[:,INPUT]=False
        if layer=="out" and name=="head.2.weight":diff[:]=False
        assert not diff.any() and torch.isfinite(w).all()
    assert count>0
    return count

def quality(z,q):
    k=z["k"]
    good=q.argmax(1)==z["a"]
    return dict(matched={name:int((mask&good[:k]).sum())for name,mask in z["masks"].items()},
                other_service_changes=int((z["plain"]&~good[:k]).sum()),protected_losses=int((~good[k:]).sum()))

def datasets(device):
    return [previous.data(device),double_data(device)]

def order(which,n):
    if which=="single":return 0
    if which=="advance":return int(n>=HALF)
    if which=="reverse":return int(n<HALF)
    assert which=="alternate"
    return n%2

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=datasets("cpu")
    checks={}
    for arm,(layer,which)in ARMS.items():
        steps=[order(which,n)for n in range(STEPS[-1])]
        assert sum(steps)==(0 if which=="single"else HALF)
        if which=="advance":assert not any(steps[:HALF])
        if which=="reverse":assert all(steps[:HALF])
        if which=="alternate":assert steps==[0,1]*HALF
        p=params(z[0],layer).requires_grad_(True)
        adam=torch.optim.Adam([p],lr=LR)
        norms=[]
        for ix in (steps[0],steps[-1]):
            adam.zero_grad(set_to_none=True)
            L=loss(z[ix],p,layer)
            if ix==0:assert torch.equal(L,previous.loss(z[ix],p,layer+"all"))
            L.backward()
            assert p.grad.norm()>0 and torch.isfinite(p.grad).all()
            norms.append(float(torch.nn.utils.clip_grad_norm_([p],1.,error_if_nonfinite=True)))
            adam.step()
        net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
        changed=write(net,layer,p.detach())
        for d in z:
            pred=predict(d,layer,p.detach())
            assert torch.allclose(pred,net.head(d["x"]),atol=2.e-5)
        checks[arm]=dict(first=steps[0],last=steps[-1],double=sum(steps),changed=changed,norms=norms)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,
        targets=[int(v["masks"]["all"].sum())for v in z],protected=[int(v["plain"].sum()) for v in z],reused_native=19039))
    print(read(OUT/"check.json"),flush=True)

def point(z,arm,n):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    course.register(folder/"config.json",cfg)
    if (folder/"summary.json").exists():return read(folder/"summary.json")
    net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
    if arm in ARMS:
        layer,which=ARMS[arm]
        p=params(z[0],layer).requires_grad_(True)
        adam=torch.optim.Adam([p],lr=LR)
        ck=folder.parent/"state.pt"
        step=0
        if ck.exists():
            obj=torch.load(ck,map_location="cpu",weights_only=False)
            assert obj["arm"]==arm and obj["registration"]==cfg["registration"]
            with torch.no_grad():p.copy_(obj["p"])
            adam.load_state_dict(obj["adam"])
            step=obj["n"]
        assert step<=n
        while step<n:
            adam.zero_grad(set_to_none=True)
            L=loss(z[order(which,step)],p,layer)
            L.backward()
            torch.nn.utils.clip_grad_norm_([p],1.,error_if_nonfinite=True)
            adam.step()
            step+=1
            if step%64==0 or step==n:
                tmp=ck.with_suffix(".tmp")
                torch.save(dict(arm=arm,p=p.detach().cpu(),registration=cfg["registration"],adam=adam.state_dict(),n=step),tmp)
                tmp.replace(ck)
        count=write(net,layer,p.detach())
        after=[]
        for d in z:
            pred=predict(d,layer,p.detach())
            q=net.head(d["x"])
            assert torch.allclose(q,pred,atol=2.e-5)
            after.append(dict(loss=float(loss(d,p.detach(),layer)),**quality(d,q)))
        course.register(folder/"fit.json",dict(changed=count,after=after,double=sum(order(which,j)for j in range(step))))
    s=head.evaluate(net,folder,cfg)
    if not n:assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    if n and arm.endswith("advance")and n<=HALF:
        other=OUT/arm.replace("advance","single")/str(n)
        assert all(torch.equal(v,state(other)[k])for k,v in state(folder).items())
    return s

def nominate():
    z=datasets("cuda")
    results=[]
    for arm,n in [("direct",0)]+[(tag,n) for n in STEPS for tag in ARMS]:
        s=point(z,arm,n)
        sv=service(OUT/arm/str(n))
        if not n:assert sv==dict(service=39,mandatory=15)
        results.append(dict(arm=arm,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],**sv,
                            **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["mandatory"],p["service"],p["native"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def online(tag,p,b,seed):
    s=head.online(tag,p,b,seed)
    if TARGET.exists():return s
    folder=HERE/"runs"/f"grpo-g4-{tag}-s{seed}-elite-transfer"/str(b)
    return dict(**s,**service(folder))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        if not (OUT/"nominations.json").exists():nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>48:
            for b in ONLINE:
                for tag in dict.fromkeys((f"{OUT.name}-direct-0",best["origin"])):
                    repeat.append(online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
