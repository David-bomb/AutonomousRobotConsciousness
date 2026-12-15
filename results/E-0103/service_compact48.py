"""Восемь прежних нейронов для старта и восемь для угловых поправок в движении."""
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

OUT=HERE/"compact48"
PREVIOUS="entryboost48"
ONLINE_COLS=PARAMS["service"]
KEEP=[5,7,10,20,27,63,79,113]
SPARE=[i for i in head.UNITS if i not in KEEP]
CSTEPS=1024
CLR=.001
LR=.001
TEMP=.025
STEPS=(16,64,256)
ARMS={name+mode:(name,s) for name in ("rescue","full","pairs")for mode,s in (("plus",1),("minus",-1))}
WIDTH=28

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_radial47.py","service_symmetry47.py","service_wake48.py","service_pairs48.py","service_lesson48.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),first=digest(START/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        kept=KEEP,freed=SPARE,compression_steps=CSTEPS,compression_lr=CLR,coefs=WIDTH,arms=ARMS,steps=STEPS,lr=LR,temperature=TEMP,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Distil the 16 previously first-only units into eight units on 3840 native and rotated train starts, center Q and penalize lost top-action margin. Retain all other parameters. Then learn one shared conditional ReLU correction per direction on the remaining eight units, only after first action. Angular bases for visible walls, fuel, repair and previous move, goal, distances and center features. Compare signed logit increase or decrease using the measured alternative rewards from 144 with or without alternative wins and close-pair objective. Frozen first-action approximation, full original and compressed controls. Per arm best held native/d32/d16/earlier plus separate best dev/stage/earlier; genuine GRPO on service columns. No external decision rules. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def starts():
    p=read(START/"result.json")
    assert read(START/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    items=[]
    for f,h in p["files"].items():
        if not f.endswith(".npz"):continue
        assert digest(START/f)==h
        with np.load(START/f,allow_pickle=False) as t:items.append(torch.from_numpy(t["head"]))
    x=torch.cat(items)
    assert x.shape==(3840,627) and (x[:,623]==1).all()
    return x

def center(q):return q-q.mean(1,keepdim=True)

def compress_state(net,x):
    teacher=net.head(x).detach()
    basis=net.head[0](x)[:,head.UNITS].relu()
    initial=teacher-basis@net.head[2].weight[:,head.UNITS].T
    w=net.head[0].weight[KEEP].detach().clone()
    v=net.head[2].weight[:,KEEP].detach().clone()
    bias=net.head[0].bias[KEEP].detach()
    truth=teacher.argmax(1)
    one=torch.nn.functional.one_hot(truth,8).bool()
    best=teacher.masked_fill(one,-torch.inf).amax(1)
    margin=(teacher.amax(1)-best).clamp(max=.025)
    def forward(w,v):
        q=initial+(x@w.T+bias).relu()@v.T
        other=q.masked_fill(one,-torch.inf).amax(1)
        gap=q.gather(1,truth[:,None])[:,0]-other
        loss=(center(q)-center(teacher)).square().mean()+10.*(margin-gap).relu().square().mean()
        return q,loss
    return (w,v),forward,teacher

@torch.no_grad()
def compress_into(net,w,v,post):
    net.head[0].weight[KEEP]=w
    net.head[2].weight[:,KEEP]=v
    top=net.head[0](post)[:,KEEP].amax(0)
    offset=(top+5.).clamp(min=0.)
    net.head[0].bias[KEEP]-=offset
    net.head[0].weight[KEEP,623]+=offset
    net.head[2].weight[:,SPARE]=0.
    assert not (net.head[0](post)[:,KEEP]>0).any()

def channels(device):
    # The 28 coefficients are folded back into 8 ordinary 627-dimensional rows and biases.
    basis=torch.zeros((8,628,WIDTH))
    angular=design("angle")[:,:8,:5]
    for g,cols in enumerate((COLUMNS[:8],COLUMNS[8:16],COLUMNS[16:],list(range(615,623)))):
        basis[:,cols,g*5:g*5+5]=angular
    u=torch.nn.functional.normalize(torch.tensor([m.value for m in MOVES],dtype=torch.float32),dim=1)
    basis[:4,546:548,20]=u[:4]
    basis[4:,546:548,21]=u[4:]
    basis[:,548,22]=1.
    basis[:,550,23]=1.
    basis[:,585,24]=1.
    basis[:,586,25]=1.
    basis[:4,-1,26]=1.
    basis[4:,-1,27]=1.
    return basis.to(device)

def transforms(x,d):
    t=torch.cat((x,x.new_ones((len(x),1))),dim=1)
    return (t@d.permute(1,0,2).reshape(628,-1)).reshape(-1,8,WIDTH)

def init(device):
    theta=torch.zeros(WIDTH,device=device)
    theta[-2:]=.04
    return theta

def logits(q,x,d,theta,sign):
    return q+sign*torch.relu(d@theta-10.*x[:,623:624])

@torch.no_grad()
def write(net,basis,theta,sign):
    out=basis@theta
    net.head[0].weight[SPARE]=out[:,:627]
    net.head[0].weight[SPARE,623]-=10.
    net.head[0].bias[SPARE]=out[:,-1]
    net.head[2].weight[:,SPARE]=sign*torch.eye(8,device=out.device)

def prep(device):
    z,(a,b,r),rescue=data_of(0)
    pair=pairs(z,(a,b,r),50,True)
    move=(z["step"][pair[1]]>0)
    pair=(a,*(t[move]for t in pair[1:]))
    pair=(*pair[:-1],pair[-1]/pair[-1].sum())
    x=z["head"].to(device)
    basis=channels(device)
    return dict(x=x,a=a.to(device),r=r.to(device),idx=z["index"].to(device),d=transforms(x,basis),basis=basis,
        data={k:tuple(t.to(device)for t in group)for k,group in dict(full=(a,b,r),rescue=(a,b,rescue),pairs=pair).items()})

def target(out,which,data):
    if which=="pairs":return pairscore(out,*data[which])
    return score(out,*data[which],temp=TEMP)

def validate(net,after=False):
    for k,W in state(SOURCE).items():
        v=net.state_dict()[k].cpu()
        diff=W.cpu()!=v
        assert torch.isfinite(v).all()
        if k in ("head.0.weight","head.0.bias"):diff[head.UNITS]=False
        if k=="head.2.weight":diff[:,head.UNITS]=False
        assert not diff.any()

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    assert len(KEEP)==len(SPARE)==8 and set(KEEP+SPARE)==set(head.UNITS)
    z=prep("cpu")
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    first=starts()
    x=z["x"]
    moving=x[:,623]==0
    assert torch.linalg.matrix_rank(z["basis"].flatten(0,1))==WIDTH
    assert not net.head[0](x[moving])[:,head.UNITS].gt(0).any()
    (w,v),comp,teacher=compress_state(net,first)
    w.requires_grad_(True)
    v.requires_grad_(True)
    initial,L=comp(w,v)
    L.backward()
    assert w.grad.norm()>0 and v.grad.norm()>0
    q=net.head(x)
    compress_into(net,w.detach(),v.detach(),x[moving])
    assert torch.allclose(net.head(first),initial.detach(),atol=2.e-5)
    assert torch.equal(net.head(x)[moving],q[moving])
    ref=net.head(x)
    checks={}
    for arm,(which,sign)in ARMS.items():
        theta=torch.linspace(-.015,.025,WIDTH,requires_grad=True)
        pred=logits(ref,x,z["d"],theta,sign)
        loss=-target(pred,which,z["data"])
        loss.backward()
        assert torch.isfinite(theta.grad).all() and theta.grad.norm()>0
        write(net,z["basis"],theta.detach(),sign)
        actual=net.head(x)
        assert torch.allclose(actual,pred,atol=2.e-5)
        assert torch.equal(actual[~moving],ref[~moving])
        checks[arm]=dict(error=float((actual-pred.detach()).abs().max()),norm=float(theta.grad.norm()))
    validate(net)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),compression_loss=float(L.detach()),checks=checks,
        steps=int(moving.sum()),starts=len(first),frozen=True))
    print(read(OUT/"check.json"),flush=True)

def fit(arm,folder,params,loss,lr,step):
    reg=digest(OUT/"registration.json")
    for p in params:p.requires_grad_(True)
    optim=torch.optim.Adam(params,lr=lr)
    file=folder.parent/"state.pt"
    n=0
    if file.exists():
        p=torch.load(file,map_location="cuda",weights_only=False)
        assert p["registration"]==reg and p["arm"]==arm
        with torch.no_grad():
            for a,b in zip(params,p["parameters"],strict=True):a.copy_(b)
        optim.load_state_dict(p["adam"])
        n=p["n"]
    assert n<=step
    while n<step:
        optim.zero_grad(set_to_none=True)
        objective=loss(*params)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optim.step()
        n+=1
        if n%128==0 or n==step:
            tmp=file.with_suffix(".tmp")
            torch.save(dict(registration=reg,arm=arm,n=n,parameters=[a.detach().cpu()for a in params],adam=optim.state_dict()),tmp)
            tmp.replace(file)
    return float(loss(*params).detach())

def point(z,arm,n,first):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    course.register(folder/"config.json",cfg)
    if (folder/"summary.json").exists():return read(folder/"summary.json")
    x=z["x"]
    moving=x[:,623]==0
    net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
    teacher=net.head(first)
    report={}
    if arm=="compress":
        (w,v),comp,_=compress_state(net,first)
        report["loss"]=fit(arm,folder,[w,v],lambda w,v:comp(w,v)[1],CLR,n)
        q0=net.head(x)
        compress_into(net,w.detach(),v.detach(),x[moving])
        assert torch.allclose(net.head(first),comp(w,v)[0],atol=2.e-5)
        assert torch.equal(net.head(x)[moving],q0[moving])
    elif arm!="direct":
        origin=OUT/"compress"/str(CSTEPS)
        base=read(origin/"summary.json")
        assert digest(origin/"weights.pt")==base["weights"]
        net=policy(origin/"weights.pt","cuda").requires_grad_(False)
        q0=net.head(x)
        control=net.head(first)
        theta=init("cuda")
        which,sign=ARMS[arm]
        def loss(t):return -target(logits(q0,x,z["d"],t,sign),which,z["data"])
        report["parent"]=base["weights"]
        report["loss"]=fit(arm,folder,[theta],loss,LR,n)
        report["coefficients"]=theta.tolist()
        write(net,z["basis"],theta.detach(),sign)
        assert torch.allclose(net.head(x),logits(q0,x,z["d"],theta.detach(),sign),atol=2.e-5)
        assert torch.equal(net.head(first),control)
    validate(net)
    q=net.head(x)
    stats,_=measured(z,q[None])
    changed=net.head(first).argmax(1)!=teacher.argmax(1)
    report.update(changed_initial=int(changed.sum()),changed_initial_native=int(changed[::4].sum()),after_start=int((q[moving].argmax(1)!=z["a"][moving]).sum()),proxy=stats[0].tolist())
    course.register(folder/"fit.json",report)
    s=head.evaluate(net,folder,cfg)
    if arm=="direct":assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    return s

def nominate():
    z=prep("cuda")
    first=starts().cuda()
    results=[]
    for arm,step in [("direct",0),("compress",CSTEPS)]+[(tag,n) for n in STEPS for tag in ARMS]:
        s=point(z,arm,step,first)
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],
                            **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    picks=results[:2]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[2:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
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
