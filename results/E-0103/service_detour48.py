"""Учебные повороты до видимости станций на ступенях 4 и 5. Одинаковая обычная сеть на оценке."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import policy,state,TARGET,ONLINE
from service_postcredit48_v2 import load,SOURCE,BANK
from service_merge48 import greedy
from service_lesson48 import PARAMS
from frontier_data import FOLDER

import numpy as np
from service_start48 import OUT as START
from service_symmetry47 import design,COLUMNS
from service_radial47 import score,MOVES
from service_postcredit48_v2 import data_of
from service_pairs48 import pairs,score as pairscore
from service_wake48 import measured

import service_compact48 as compact
from service_compact48 import SPARE,starts,validate
from service_gradebank48 import OUT as BANK4,verify
from service_postcredit48_v2 import load

OUT=HERE/"detour48"
PREVIOUS="compact48"
INIT=compact.OUT/"compress"/str(compact.CSTEPS)
ONLINE_COLS=PARAMS["service"]
LR=.01
STEPS=(32,128,512)
ARMS={key+mode:(key,w)for key in ("four","one","two")for mode,w in (("base",0.),("retain",80.))}
WIDTH=28

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),source=INIT.relative_to(HERE).as_posix(),
        compression=digest(compact.OUT/"registration.json"),grade=digest(BANK4/"result.json"),first=digest(START/"result.json"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_postcredit48_v2.py","service_forkgrade48.py","service_secondfork48.py",
            "service_gradebank48.py","service_compact48.py","service_radial47.py","service_symmetry47.py","service_wake48.py","service_lesson48.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        freed=SPARE,coefs=WIDTH*2,arms=ARMS,steps=STEPS,lr=LR,margin=.05,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Use up to 328 actual successful complete train tapes from 144 with at most two changed commands. Independent lessons: 160 maps in stage 4, those plus 88 stage 5 solved with one turn, all 328 including 80 solved with two turns. Fit two tied ReLU activations per axial direction in 8 slots freed in 168. Squared margin loss on corrected actions and preserve other successful steps in the selected tapes. Compare without/with anchors from all native winners after the start. Never condition inference on a stage, sensor threshold or route information. Direct and compressed controls, per arm best retained native/d32/d16/earlier plus separate best dev and stage. GRPO on service columns. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def channels(device):
    # The same relative angular coefficients are learned for all cardinal actions.
    b=compact.channels(device)[:4].clone()
    b[:,546:548,21]=torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]],device=device)
    b[:,549,27]=1.
    b[:,551,27]=-1.
    return b

def init(device):
    theta=torch.zeros((WIDTH,2),device=device)
    theta[26,:]=.25
    return theta

def logits(q,d,theta):
    # Only non-initial observations are used for fitting.
    extra=torch.relu(d@theta)
    return torch.cat((q[:,:4]+extra[:,:,0]-extra[:,:,1],q[:,4:]),dim=1)

@torch.no_grad()
def write(net,basis,theta):
    out=(basis@theta).permute(2,0,1).reshape(8,628)
    net.head[0].weight[SPARE]=out[:,:627]
    net.head[0].weight[SPARE,623]=-100.
    net.head[0].bias[SPARE]=out[:,-1]
    eye=torch.eye(8,device=out.device)[:,:4]
    net.head[2].weight[:,SPARE]=torch.cat([eye,-eye],1)

def gap(q,a):
    return q.gather(1,a[:,None])[:,0]-q.masked_fill(torch.nn.functional.one_hot(a,8).bool(),-torch.inf).amax(1)

def data(device):
    sample=verify()
    z,_=load()
    active=sample["step"]>0
    protect=(z["step"]>0)&(z["won"]>0)
    x=torch.cat([sample["head"][active],z["head"][protect]]).to(device)
    a=torch.cat([sample["action"][active],z["action"][protect]]).to(device)
    assert (x[:,623]==0).all()
    b=channels(device)
    expanded=torch.cat([x,x.new_ones((len(x),1))],dim=1)
    d=(expanded@b.permute(1,0,2).reshape(628,-1)).reshape(len(x),4,WIDTH)
    change=sample["change"][active]>0
    f=sample["phase"][active]==4
    single=sample["amount"][active]<=1
    assert (change&f).sum()==80 and (change&single).sum()==168 and change.sum()==328
    k=len(change)
    ref=torch.zeros(len(x),dtype=torch.bool)
    ref[k:]=True
    assert ref.sum()==18666
    pick=dict(four=f,one=single,two=f|~f)
    masks={}
    for key,m in pick.items():
        wt=(m&change).float()
        other=(m&~change).float()
        wt=wt/wt.sum()+8.*other/other.sum()
        masks[key]=torch.cat([wt,torch.zeros(len(x)-k)]).to(device)
    return dict(x=x,a=a,basis=b,d=d,k=k,masks=masks,ref=ref.to(device),change=change.to(device),id=sample["index"][active].to(device))

def losses(z,q):
    original=gap(q,z["a"])
    k=z["k"]
    rate=(original*.5).clamp(min=.005,max=.05)
    rate[:k]=torch.where(z["change"],.05,rate[:k])
    return rate

def loss(z,q,theta,margin,arm):
    key,penalty=ARMS[arm]
    score=logits(q,z["d"],theta)
    diff=(margin-gap(score,z["a"])).relu().square()
    return (diff*z["masks"][key]).sum()+penalty*diff[z["ref"]].mean()

@torch.no_grad()
def quality(z,q):
    k=z["k"]
    error=q.argmax(1)!=z["a"]
    ids=z["id"][error[:k]]
    return dict(action_errors=int(error[:k].sum()),full_post_steps_matching=328-len(torch.unique(ids)),
                failed_corrections=int(error[:k][z["change"]].sum()),protected_changes=int(error[k:].sum()))

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=data("cpu")
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    first=starts()
    net.head[2].weight[:,SPARE]=0.
    ref=net.head(first)
    q=net.head(z["x"])
    margins=losses(z,q)
    before=quality(z,q)
    assert before["failed_corrections"]==before["action_errors"]==328 and before["protected_changes"]==0
    checks={}
    for arm in ARMS:
        theta=init("cpu").requires_grad_(True)
        L=loss(z,q,theta,margins,arm)
        L.backward()
        assert L>0 and theta.grad.norm()>0 and torch.isfinite(theta.grad).all()
        checks[arm]=dict(loss=float(L.detach()),norm=float(theta.grad.norm()))
    t=torch.linspace(-.2,.3,2*WIDTH).reshape(WIDTH,2)
    write(net,z["basis"],t)
    pred=logits(q,z["d"],t)
    actual=net.head(z["x"])
    assert torch.allclose(pred,actual,atol=2.e-5) and torch.equal(net.head(first),ref)
    validate(net)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,before=before,
        post_steps=z["k"],protected=len(q)-z["k"],unchanged_start=True,error=float((pred-actual).abs().max())))
    print(read(OUT/"check.json"),flush=True)

def parent():
    cfg=read(INIT/"config.json")
    assert cfg["registration"]==digest(compact.OUT/"registration.json")
    assert cfg["arm"]=="compress" and cfg["budget"]==compact.CSTEPS
    assert read(INIT/"summary.json")["weights"]==digest(INIT/"weights.pt")
    return policy(INIT/"weights.pt","cuda").requires_grad_(False)

def point(z,arm,n,first):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    course.register(folder/"config.json",cfg)
    if (folder/"summary.json").exists():return read(folder/"summary.json")
    net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False) if arm=="direct" else parent()
    q=net.head(z["x"])
    control=net.head(first)
    report=dict(parent=digest((SOURCE if arm=="direct" else INIT)/"weights.pt"),initial=quality(z,q))
    if arm in ARMS:
        t=init("cuda")
        margin=losses(z,q)
        def objective(theta):return loss(z,q,theta,margin,arm)
        with patch.object(compact,"OUT",OUT):
            report["loss"]=compact.fit(arm,folder,[t],objective,LR,n)
        report["coefficients"]=t.tolist()
        write(net,z["basis"],t.detach())
        assert torch.allclose(net.head(z["x"]),logits(q,z["d"],t.detach()),atol=2.e-5)
        assert torch.equal(net.head(first),control)
    validate(net)
    report["after"]=quality(z,net.head(z["x"]))
    course.register(folder/"fit.json",report)
    s=head.evaluate(net,folder,cfg)
    if not n:
        origin=SOURCE if arm=="direct" else INIT
        assert read(folder/"dev/rides.json")==read(origin/"dev/rides.json")
    return s

def nominate():
    z=data("cuda")
    first=starts().cuda()
    results=[]
    for arm,step in [("direct",0),("compress",0)]+[(tag,n) for n in STEPS for tag in ARMS]:
        s=point(z,arm,step,first)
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
        if not (OUT/"nominations.json").exists():nominate()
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
