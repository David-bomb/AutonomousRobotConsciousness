"""Сохранение действий лидера при обучении выборочному отклонению к сервису."""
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

import service_compact48 as compact
from service_linear48 import verified,collapse,OUT as LINEAR
from service_relu48 import validate
from service_detour48 import channels,gap
from service_gradebank48 import OUT as BANK4,verify as grade
from service_twotapes48 import OUT as EXTRA,verify as extended

OUT=HERE/"select48"
PREVIOUS="reluvisit48"
ONLINE_COLS=PARAMS["service"]
TAKE=verified()["small"]
LR=.01
STEPS=(64,256,1024)
WIDTH=28
ARMS={source+penalty+sign:(source,v,g)for source in ("grade","extra","mixed")for penalty,v in (("norm",0.),("sparse",10.)) for sign,g in (("raise",1.),("lower",-1.))}

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_postcredit48_v2.py","service_twotapes48.py","service_gradebank48.py",
            "service_linear48.py","service_relu48.py","service_detour48.py","service_compact48.py","service_radial47.py",
            "service_symmetry47.py","service_lesson48.py","service_head_training.py","service_window_training.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),linear=digest(LINEAR/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        course=digest(BANK4/"result.json"),extra=digest(EXTRA/"result.json"),take=TAKE,
        coefs=WIDTH,arms=ARMS,steps=STEPS,lr=LR,margin=.025,keep=80.,lessons=8.,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Small fold from phase 184 leaves all choices intact on the checked 88226 public train inputs. Use only its four free units, one per cardinal action. Compare increasing and decreasing scores with the same tied parameters across directions. Compare grade 4 and 5, extra service bank with up to two corrections, or equal weight mixture. Train only on post-start corrections between cardinal actions. Preserve unmodified post-start steps of chosen lessons and all original native train winners. Compare margin protection with and without additional penalty on the size of active corrections on native winners. Per arm best native/d32/d16/earlier plus best dev and stage. Two controls. Genuine GRPO and no extra policy at inference. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def data(device):
    native,_=load()
    guard=(native["step"]>0)&(native["won"]>0)
    assert int(guard.sum())==18666
    groups={}
    xs=[]
    labels=[]
    flags=[]
    for name,p in (("grade",grade()),("extra",extended())):
        moved=p["change"]>0
        take=(p["step"]>0)&(~moved|((p["action"]<4)&(p["q"].argmax(1)<4)))
        lower=sum(map(len,xs))
        xs.append(p["head"][take])
        labels.append(p["action"][take])
        flags.append(moved[take])
        groups[name]=(lower,lower+len(xs[-1]))
    end=sum(map(len,xs))
    xs.append(native["head"][guard])
    labels.append(native["action"][guard])
    flags.append(torch.zeros(int(guard.sum()),dtype=torch.bool))
    x=torch.cat(xs).to(device)
    a=torch.cat(labels).to(device)
    change=torch.cat(flags).to(device)
    weights={}
    for name,(i,j)in groups.items():
        w=x.new_zeros(len(x))
        m=change[i:j]
        assert int(m.sum())==dict(grade=328,extra=331)[name]
        w[i:j]=m.float()/m.sum()+8.*(~m).float()/(~m).sum()
        weights[name]=w
    weights["mixed"]=.5*(weights["grade"]+weights["extra"])
    assert (x[:,623]==0).all()
    b=channels(device)
    d=(torch.cat([x,x.new_ones((len(x),1))],1)@b.permute(1,0,2).reshape(628,-1)).reshape(len(x),4,WIDTH)
    return dict(x=x,a=a,change=change,groups=groups,end=end,basis=b,d=d,weights=weights)

def init(device):
    theta=torch.zeros(WIDTH,device=device)
    theta[26]=.05
    return theta

def logits(z,q,t,sign):
    extra=torch.relu(z["d"]@t)
    return torch.cat([q[:,:4]+sign*extra,q[:,4:]],1)

@torch.no_grad()
def write(net,basis,spare,t,sign):
    assert len(spare)==4
    out=basis@t
    net.head[0].weight[spare]=out[:,:627]
    net.head[0].weight[spare,623]=-100.
    net.head[0].bias[spare]=out[:,-1]
    net.head[2].weight[:,spare]=sign*torch.eye(8,device=out.device)[:,:4]

def margins(z,q):
    return torch.where(z["change"],.025,(gap(q,z["a"])*.5).clamp(min=.005,max=.05))

def loss(z,q,t,margin,arm):
    key,penalty,sign=ARMS[arm]
    value=logits(z,q,t,sign)
    diff=(margin-gap(value,z["a"])).relu().square()
    e=z["end"]
    return (diff*z["weights"][key]).sum()+80.*diff[e:].mean()+penalty*(value[e:,:4]-q[e:,:4]).square().mean()

@torch.no_grad()
def quality(z,q,reference):
    result={}
    ok=q.argmax(1)==z["a"]
    for name,(i,j)in z["groups"].items():
        selected=z["change"][i:j]
        result[name]=dict(matched=int((ok[i:j]&selected).sum()),lost=int((~ok[i:j]&~selected).sum()))
    result["lost_native_steps"]=int((~ok[z["end"]:]).sum())
    result["altered_native_scores"]=int((q[z["end"]:]!=reference[z["end"]:]).any(1).sum())
    return result

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=data("cpu")
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    ref=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    first=compact.starts()
    assert torch.equal(net.head(z["x"]).argmax(1)!=z["a"],z["change"])
    spare=collapse(net,TAKE)
    base=net.head(first)
    q=net.head(z["x"])
    margin=margins(z,q)
    before=quality(z,q,q)
    assert before["lost_native_steps"]==0 and torch.equal(base.argmax(1),ref.head(first).argmax(1))
    checks={}
    for arm,(_,penalty,sign)in ARMS.items():
        theta=init("cpu").requires_grad_(True)
        L=loss(z,q,theta,margin,arm)
        L.backward()
        assert L>0 and theta.grad.norm()>0 and torch.isfinite(theta.grad).all()
        t=torch.linspace(-.2,.3,WIDTH)
        write(net,z["basis"],spare,t,sign)
        pred=logits(z,q,t,sign)
        now=net.head(z["x"])
        assert torch.allclose(pred,now,atol=2.e-5) and torch.equal(net.head(first),base)
        validate(net,ref,TAKE)
        checks[arm]=dict(loss=float(L.detach()),norm=float(theta.grad.norm()),error=float((now-pred).abs().max()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,before=before,
        turns=int(z["change"].sum()),groups=z["groups"],protected=len(q)-z["end"],unchanged_start=True))
    print(before,flush=True)

def point(z,arm,n,first):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
    ref=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
    if arm!="direct":spare=collapse(net,TAKE)
    control=net.head(first)
    q=net.head(z["x"])
    report=dict(initial=quality(z,q,q))
    if arm in ARMS:
        margin=margins(z,q)
        t=init("cuda")
        def objective(theta):return loss(z,q,theta,margin,arm)
        with patch.object(compact,"OUT",OUT):
            report["loss"]=compact.fit(arm,folder,[t],objective,LR,n)
        report["coefficients"]=t.tolist()
        sign=ARMS[arm][2]
        write(net,z["basis"],spare,t.detach(),sign)
        assert torch.allclose(net.head(z["x"]),logits(z,q,t.detach(),sign),atol=2.e-5)
        assert torch.equal(net.head(first),control)
    validate(net,ref,TAKE)
    report["after"]=quality(z,net.head(z["x"]),q)
    course.register(folder/"fit.json",report)
    s=head.evaluate(net,folder,cfg)
    if arm=="direct":assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    return s

def nominate():
    z=data("cuda")
    first=compact.starts().cuda()
    results=[]
    for arm,step in [("direct",0),("small",0)]+[(tag,n) for n in STEPS for tag in ARMS]:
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
