"""Стабилизировать перенос с помощью зазора между оценками команд. Обычный Navigator на оценке."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy
from service_memory46_training import load,SOURCE,TRIAL

OUT=HERE/"preserve46"
ARMS={"free":0.,"one":1.,"strong":32.}
STEPS=(32,128,512,2048)
COLUMNS=list(range(512,627))
LR=.0001
MARGIN=.04
CUTOFF=.25

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_memory46_training.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,batch="all 18723 anchors and 64 low-gap corrections",margin=MARGIN,cutoff=CUTOFF,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Only preparatory objective changes. On train failures with real successful one-action continuation and logit gap <=.25, select highest original logit among actually successful moves. Regress squared hinge to make selected action lead by .04 weighted by achieved return. On successful complete original train trajectories keep original command with at least half the original margin capped at .04. Individual anchor weight 0,1,32, normalization by number of corrections. All 8 logits retained, no inference filters. Update only local CNN and public local feature columns (115) in hidden layer. Evaluate usual greedy Navigator. Direct GRPO plus each arm's best by held native40/d32/d16/earlier and separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def margin(q,a):
    chosen=q.gather(1,a[:,None])[:,0]
    rival=q.scatter(1,a[:,None],-torch.inf).amax(1)
    return chosen-rival

def examples(z):
    q=z["q"]
    r=z["rewards"]
    candidate=torch.where(r>0,q,-torch.inf).argmax(1)
    gap=q.amax(1)-q.gather(1,candidate[:,None])[:,0]
    take=z["rescue"]&(gap<=CUTOFF)
    anchor=z["won"]>0
    idx=take|anchor
    a=torch.where(take,candidate,z["action"])
    m=torch.where(take,MARGIN,torch.clamp(.5*margin(q,a),max=MARGIN))
    weights=r.gather(1,a[:,None])[:,0]*take
    assert (gap[take]>0).all() and (weights[take]>=.85).all()
    assert not (take&anchor).any() and int(take.sum())==64 and int(anchor.sum())==18723
    return tuple(v[idx] for v in (z["head"],a,m,weights,anchor))

def loss(q,a,m,w,anchor,scale):
    return ((m-margin(q,a)).relu().square()*(w+scale*anchor)).sum()/64

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def check():
    torch.set_num_threads(1)
    z=load()
    x,a,m,w,anchor=examples(z)
    with restrict():
        net=window.limit(policy(SOURCE/"weights.pt","cpu"))
        sd=state(SOURCE)
        pred=net.head(x)
        assert not ((m-margin(pred,a)>0)&anchor).any()
        assert torch.all(m[~anchor]==MARGIN)
        # Numerical gradient away from ties and boundary.
        gen=torch.Generator().manual_seed(SEED)
        q=torch.randn(11,8,generator=gen,dtype=torch.float64,requires_grad=True)
        args=(a[:11],m[:11].double(),w[:11].double(),anchor[:11],32.)
        assert torch.autograd.gradcheck(loss,(q,*args),atol=1.e-6,rtol=1.e-5)
        assert torch.equal(loss(pred,a,m,w,anchor,0.),loss(pred,a,m,w,anchor,32.))
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        loss(pred,a,m,w,anchor,32.).backward()
        adam.step()
        changed=window.diff(sd,net.state_dict())
        assert 0<changed<=14720
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        anchors=int(anchor.sum()),corrections=int((~anchor).sum()),gradcheck=True,initial_positive_anchor_loss=0))
    print(read(OUT/"check.json"),flush=True)

def train(arm,step,examples_gpu):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    net=window.limit(policy(SOURCE/"weights.pt","cuda"))
    if step:
        x,a,m,w,anchor=examples_gpu
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        ck=folder.parent/"state.pt"
        n=0
        total=0.
        if ck.exists():
            p=torch.load(ck,map_location="cpu",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            net.load_state_dict(p["net"])
            adam.load_state_dict(p["adam"])
            n=p["n"]
            total=p["total"]
        assert n<=step
        while n<step:
            adam.zero_grad(set_to_none=True)
            L=loss(net.head(x),a,m,w,anchor,ARMS[arm])
            L.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            adam.step()
            n+=1
            total+=float(L.detach())
            if n%256==0 or n==step:
                tmp=ck.with_suffix(".tmp")
                torch.save(dict(net=net.state_dict(),adam=adam.state_dict(),n=n,total=total,arm=arm,registration=cfg["registration"]),tmp)
                tmp.replace(ck)
        with torch.no_grad():
            pred=net.head(x)
            course.register(folder/"fit.json",dict(loss=total/step,violations=int(((margin(pred,a)<m)&anchor).sum()),
                corrected=int(((pred.argmax(1)==a)&~anchor).sum()),changed=int(((pred.argmax(1)!=a)&anchor).sum())))
    return head.evaluate(net,folder,cfg)

def nominate():
    z=load()
    ex=tuple(v.cuda() for v in examples(z))
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=train(arm,step,ex)
        folder=OUT/arm/str(step)
        changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        with torch.no_grad():pred=policy(folder/"weights.pt","cpu").head(z["head"]).argmax(1)
        switched=(z["won"]>0)&(pred!=z["action"])
        fixed=z["rescue"]&(z["rewards"][torch.arange(len(pred)),pred]>0)
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            corrected=int(fixed.sum()),corrected_tasks=len(torch.unique(z["index"][fixed])),
                            changed_won_states=int(switched.sum()),changed_won_tasks=len(torch.unique(z["index"][switched])),
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'preserve46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"repeat-start46/complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys(("preserve46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
