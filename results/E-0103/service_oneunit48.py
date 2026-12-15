"""Калибровка одного слабого нейрона по наблюдаемым парам действий с разным исходом."""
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

from service_post48 import mask
from service_wake48 import measured

OUT=HERE/"oneunit48"
PREVIOUS="serviceclose48"
ONLINE_COLS=PARAMS["service"]
UNIT=30
INPUTS={"local":list(range(544,623)),"cnn":list(range(512,544)),"both":list(range(512,623))}
SHIFTS=(-1.,-.5,-.25,0.,.25,.5)
STRENGTH=(.025,.05,.10,.20,.40)
RIDGES=(.01,.1,1.,10.)
SIGNS=(1,-1)
CATEGORIES=("raise","lower")

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_wake48.py","service_lesson48.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        unit=UNIT,inputs=INPUTS,offsets=SHIFTS,strengths=STRENGTH,ridges=RIDGES,signs=SIGNS,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Removing unit 30 affected only three actions among all cached observations from 144. Learn one conditional logit correction for a single action. Use later pairs with different outcomes and gap up to .5 on 768/960 training parents, fit balanced ridge by closed form on CUDA, optimize strength and threshold by observed first deviation reward. Remaining 192 parents only for reporting. Compare 3 feature sets, promoting the alternative vs lowering the original action, keep best score per pair of choices, plus direct and ablated. No added nodes, rules or external data. Actual GRPO on service columns. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def prepare(device):
    z,(a,b,r)=load()
    net=policy(SOURCE/"weights.pt",device).requires_grad_(False)
    x=z["head"].to(device)
    q=net.head(x)
    act=net.head[0](x)[:,UNIT].relu()
    q0=q-act[:,None]*net.head[2].weight[:,UNIT][None]
    assert torch.equal(q.argmax(1),a.to(device))
    seen=torch.from_numpy(mask({k:v.numpy()for k,v in z.items() if k in ("q","step","action")}))
    gap=z["q"].max(1,keepdim=True).values-z["q"]
    allowed=seen&(gap<=.50)&(z["step"][:,None]>0)
    good=r>0
    pair=allowed&((z["won"][:,None]>0)!=good)
    assert int(pair.sum())==1378 and int((pair&good).sum())==473
    fit=z["index"]%5!=0
    i,j=torch.where(pair&fit[:,None])
    return dict(x=x,q=q,q0=q0,a=a.to(device),r=r.to(device),idx=z["index"].to(device),at=(z["step"]==0).to(device),
             i=i.to(device),j=j.to(device),y=(good[i,j]*2.-1.).to(device),fit=fit.to(device))

def classifier(z,group,sign,d):
    cols=INPUTS[group]
    X=z["x"]
    i,j=z["i"],z["j"]
    keep=(j==d) if sign>0 else (z["a"][i]==d)
    y=z["y"][keep].double()
    assert y.min()<0 and y.max()>0
    x=X[i[keep]][:,cols].double()
    mean=x.mean(0)
    std=x.std(0).clamp(min=.01)
    x=(x-mean)/std
    w=torch.where(y>0,.5/(y>0).sum(),.5/(y<0).sum())
    avg=(w[:,None]*x).sum(0)
    x=x-avg
    cov=x.T@(w[:,None]*x)
    rhs=x.T@(w*y)
    eye=torch.eye(len(cols),device=x.device,dtype=x.dtype)
    theta=torch.linalg.solve(cov[None]+torch.tensor(RIDGES,device=x.device,dtype=x.dtype)[:,None,None]*eye,rhs.expand(len(RIDGES),-1).unsqueeze(-1)).squeeze(-1)
    theta=theta/(x@theta.T).square().mean(0).sqrt().clamp(min=1.e-6)[:,None]
    W=X.new_zeros((len(RIDGES),627))
    W[:,cols]=(theta/std).float()
    B=(-(theta@(avg+mean/std))).float()
    # Do not let the new unit change the first command, using only the ordinary no-previous-action column.
    W[:,623]=-((W.abs().sum(1)+B.abs()+10.).clamp(min=50.))
    return W,B,dict(rescues=int((y>0).sum()),losses=int((y<0).sum()))

def install(net,p):
    if p is None:return
    net.head[2].weight[:,UNIT]=0.
    if p["kind"]=="disabled":return
    W=net.head[0].weight
    W[UNIT]=W.new_tensor(p["weights"])
    net.head[0].bias[UNIT]=p["bias"]
    net.head[2].weight[p["direction"],UNIT]=p["amplitude"]

def proposal(z,group,sign,d):
    w,b,n=classifier(z,group,sign,d)
    h=z["x"]@w.T+b
    assert (h[z["at"]].max()+max(SHIFTS))<0
    points=[(k,t,sign*v)for k in range(len(RIDGES))for t in SHIFTS for v in STRENGTH]
    scores=[]
    for start in range(0,len(points),16):
        batch=points[start:start+16]
        index,shift,amp=zip(*batch,strict=True)
        side=(h[:,list(index)].T+h.new_tensor(shift)[:,None]).relu()*h.new_tensor(amp)[:,None]
        pred=z["q0"].expand(len(batch),-1,-1).clone()
        pred[:,:,d]+=side
        stats,_=measured(z,pred)
        scores+=stats.tolist()
    top=max(range(len(points)),key=lambda k:scores[k][:4])
    k,t,amp=points[top]
    pick=dict(kind=group,sign=sign,direction=d,amplitude=amp,ridge=RIDGES[k],offset=t,
              fit=scores[top][:4],hold=scores[top][-1],weights=w[k].tolist(),bias=float(b[k]+t),counts=n)
    return dict(pick=pick,points=points,scores=scores)

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=prepare("cpu")
    mismatch=z["q0"].argmax(1)!=z["a"]
    assert int(mismatch.sum())==3 and not mismatch[z["at"]].any()
    checks={}
    for group in INPUTS:
        for sign in SIGNS:
            for d in range(8):
                w,b,n=classifier(z,group,sign,d)
                assert torch.isfinite(w).all() and torch.isfinite(b).all()
                assert (z["x"][z["at"]]@w.T+b).max()+max(SHIFTS)<0
            rec=proposal(z,group,sign,1)["pick"]
            net=policy(SOURCE/"weights.pt","cpu")
            install(net,rec)
            q=net.head(z["x"])
            delta=q-z["q0"]
            assert (delta[:,1]*sign>=-2.e-5).all()
            delta[:,1]=0.
            assert delta.abs().max()<2.e-5
            assert torch.equal(q[z["at"]].argmax(1),z["a"][z["at"]])
            actual,reward=measured(z,q[None])
            assert torch.equal(reward[0],greedy(q,z["a"],z["idx"],z["r"]))
            checks[group+str(sign)]=dict(fit=rec["fit"],actual=actual[0].tolist())
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),unit=UNIT,changed=3,
        tests=checks,fit=768,unused=192,pairs=len(z["i"]),first_unchanged=True))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z=prepare("cuda")
    before,_=measured(z,z["q"][None])
    paths={}
    picks={"direct":None,"disabled":dict(kind="disabled")}
    for group in INPUTS:
        for sign,c in zip(SIGNS,CATEGORIES,strict=True):
            tag=group+c
            candidates=[proposal(z,group,sign,d)for d in range(8)]
            paths[tag]=candidates
            picks[tag]=max((p["pick"] for p in candidates),key=lambda p:p["fit"])
    course.register(file,dict(paths=paths,picks=picks,before=before[0].tolist(),registration=digest(OUT/"registration.json")))
    return read(file)

@torch.inference_mode()
def nominate():
    control=screening()
    assert control["registration"]==digest(OUT/"registration.json")
    results=[]
    z=prepare("cuda")
    for tag,rec in control["picks"].items():
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=rec,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda")
        install(net,rec)
        current=net.head(z["x"])
        assert torch.equal(current[z["at"]].argmax(1),z["a"][z["at"]])
        stats,_=measured(z,current[None])
        s=head.evaluate(net,folder,cfg)
        if tag=="direct":assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=rec,proxy=stats[0].tolist(),
                       **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    nominees={f'{OUT.name}-{p["arm"]}-0':p for p in results}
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
