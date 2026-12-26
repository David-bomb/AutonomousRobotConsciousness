"""Калибровка групп признаков по полным успешным учебным лентам 46. В поездке остаётся штатный Navigator."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy
from service_memory46_training import load,SOURCE,TRIAL
from service_window_returns import target,objective

OUT=HERE/"conf46"
GROUPS={"map":list(range(512)),"agent":list(range(512,544)),"location":[544,545],"goal":[546,547],
    "distance":[548,549,550,551],"wall":[553+7*i for i in range(9)],
    "stations":[552+7*i+j for i in range(9) for j in (5,6)],
    "previous":list(range(615,623))+[624,625]}
ARMS={"goal":["goal"],"past":["previous"],"service":["distance","stations"],
      "memory":["map","agent"],"joint":list(GROUPS)}
STEPS=(4,16,64)
LR=.003
BOUND=.15
COLUMNS=list(range(512,544))

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),source=digest(TRIAL/"result.json"),
        anchor=digest(HERE/"entry46/native/result.json"),previous=digest(HERE/"gain46/registration.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_orbit46_training.py","service_memory46_training.py","service_head_training.py","service_window_returns.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,groups=GROUPS,bound=BOUND,columns=COLUMNS,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Constrained weight calibration from 46. One common multiplier per group of columns in first head matrix. Same group constraints as phase 120. Minimize full batch cross entropy on actual greedy actions of 361 successful native train tapes with 18723 inputs, weighted by realized return. Compare confidence increase on successful actions against previous training on alternative branches. Project factors to [.85,1.15]. Adam on CUDA. Materialize in standard state dict. No changes in observation, model size or runtime. Direct control and each best native40/d32/d16/earlier plus separate best dev/stage/earlier. GRPO restricted to local CNN 32 columns in head, repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def bank():
    from service_entry46 import OUT as RUNS
    ref=read(RUNS/"native/result.json")
    assert ref["registration"]==digest(RUNS/"registration.json") and read(RUNS/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    records={}
    for file,h in ref["files"].items():
        assert digest(RUNS/"native"/file)==h
        for t in read(RUNS/"native"/file):records[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(records)==960
    rewards=torch.tensor([records[row["name"]]["actual_return"] for row in rows])
    z=load()
    active=z["won"]>0
    assert active.sum()==18723
    x,q,a=(z[k][active] for k in ("head","q","action"))
    w=rewards[z["index"][active]]
    assert torch.equal(q.argmax(1),a) and (w>=.85).all()
    assert [int(records[rows[i]["name"]]["commands"][j]) for i,j in zip(z["index"][active].tolist(),z["step"][active].tolist())]==a.tolist()
    r=F.one_hot(a,8).float()*w[:,None]
    return x,q,r,r

def masks(keys):
    a=torch.zeros(len(keys),627)
    for i,k in enumerate(keys):a[i,GROUPS[k]]=1.
    assert (a.sum(0)<=1).all()
    return a

def matrix(w,gain,groups):
    return w*(1.+gain@groups)

def score(net,x,g,groups):
    W=matrix(net.head[0].weight,g,groups)
    return net.head[2](F.linear(x,W,net.head[0].bias).relu())

def check():
    torch.set_num_threads(1)
    x,q,r,t=bank()
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    assert torch.allclose(net.head(x),q,atol=1.e-5) and torch.equal(net.head(x).argmax(1),q.argmax(1))
    assert torch.equal(t.sum(1),r.amax(1)) and (t.sum(1)>=.85).all() and (t.sum(1)<=1).all()
    assert torch.allclose(objective(q,t),(t.sum(1)*F.cross_entropy(q/.25,q.argmax(1),reduction="none")).mean())
    net.double()
    groups=masks(ARMS["joint"]).double()
    g=torch.zeros(len(groups),dtype=torch.float64,requires_grad=True)
    inputs=x[:96].double()
    fun=lambda v:objective(score(net,inputs,v,groups),t[:96].double())
    assert torch.autograd.gradcheck(fun,(g,),eps=1.e-7,atol=1.e-5,rtol=1.e-4)
    baseline=net.head(inputs)
    assert torch.equal(score(net,inputs,g,groups),baseline)
    shifted=matrix(net.head[0].weight,g+.03,groups)
    unchanged=groups.sum(0)==0
    assert torch.equal(shifted[:,unchanged],net.head[0].weight[:,unchanged])
    assert not (groups[:,623]>0).any() and not (groups[:,626]>0).any()
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),views=len(x),
        positive=int((r.amax(1)>0).sum()),gradcheck=True,dimensions={k:len(v) for k,v in ARMS.items()}))
    print(read(OUT/"check.json"),flush=True)

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def train(arm,step,ex):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
    if step:
        x,q,r,t=ex
        keys=ARMS[arm]
        groups=masks(keys).cuda()
        g=torch.zeros(len(keys),device="cuda",requires_grad=True)
        adam=torch.optim.Adam([g],lr=LR)
        ck=folder.parent/"state.pt"
        n=0
        total=0.
        if ck.exists():
            p=torch.load(ck,map_location="cpu",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            with torch.no_grad():g.copy_(p["gain"])
            adam.load_state_dict(p["adam"])
            n=p["n"]
            total=p["total"]
        assert n<=step
        while n<step:
            adam.zero_grad(set_to_none=True)
            L=objective(score(net,x,g,groups),t)
            L.backward()
            torch.nn.utils.clip_grad_norm_([g],1.,error_if_nonfinite=True)
            adam.step()
            with torch.no_grad():g.clamp_(-BOUND,BOUND)
            n+=1
            total+=float(L.detach())
        tmp=ck.with_suffix(".tmp")
        torch.save(dict(gain=g.detach().cpu(),adam=adam.state_dict(),n=n,total=total,arm=arm,registration=cfg["registration"]),tmp)
        tmp.replace(ck)
        with torch.no_grad():
            p=score(net,x,g,groups)
            net.head[0].weight.copy_(matrix(net.head[0].weight,g,groups))
            assert torch.equal(p,net.head(x)) and torch.isfinite(p).all()
            old=q.argmax(1)
            new=p.argmax(1)
            before=r[torch.arange(len(x),device="cuda"),old]>0
            after=r[torch.arange(len(x),device="cuda"),new]>0
            course.register(folder/"fit.json",dict(loss=total/step,scales=dict(zip(keys,(g+1).tolist(),strict=True)),
                    preserved=int(after.sum()),lost=int((before&~after).sum())))
    return head.evaluate(net,folder,cfg)

def nominate():
    ex=tuple(v.cuda() for v in bank())
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=train(arm,step,ex)
        folder=OUT/arm/str(step)
        cols=sorted(set(i for k in ARMS.get(arm,[]) for i in GROUPS[k]))
        with patch.object(window,"COLUMNS",cols):
            changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'conf46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"gain46/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with restrict():
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>46:
            for b in ONLINE:
                for tag in dict.fromkeys(("conf46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
