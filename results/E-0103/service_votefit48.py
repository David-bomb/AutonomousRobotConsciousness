"""Сгладить оценки поворотами одного и того же пройденного пути на train."""
from pathlib import Path
import numpy as np
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import policy,state,TARGET,ONLINE
from service_postcredit48_v2 import load,SOURCE,BANK
from service_vote48 import OUT as PEERS,verified
from service_merge48 import greedy
from service_lesson48 import PARAMS
from frontier_data import FOLDER

OUT=HERE/"votefit48"
PREVIOUS="firstgreedy48"
ONLINE_COLS=PARAMS["service"]
METHODS=(4,8)
AMOUNTS=(.05,.20,.40,1.)
RIDGE=.0001
ARMS={f"n{k}{mode}{int(100*t):03d}":(k,mode,t) for mode in ("all","any") for t in AMOUNTS for k in METHODS}

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_vote48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),peer=digest(PEERS/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        arms=ARMS,ridge=RIDGE,columns=ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same full native training trajectory viewed under four rotations, or all eight dihedral transforms. Align action indices, average scores, center each 8-vector residual. Compare unconditional transfer and corrections only on failed states where the new best action has measured favorable return (weight 64 times realized return and anchor remaining views). Solve ridge for output bias and weights on 768 parents only, scale by 5%, 20%, 40% or 100%. Report first-change return on training and 192 other train parents. No transformed views, action offsets or external modules in deployment. Genuine GRPO on service columns. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def dataset():
    z,data=load()
    all_q=verified()
    assert torch.allclose(all_q[:,0],z["q"],rtol=0.,atol=2.e-5)
    return z,data,{n:all_q[:,:n].mean(1)for n in METHODS}

def features(net,x):
    h=net.head[0](x).relu()
    return torch.cat((h,torch.ones_like(h[:,:1])),1)

def target(z,data,q,mode,scale):
    a,_,r=data
    d=q-z["q"]
    d=d-d.mean(1,keepdim=True)
    b=q.argmax(1)
    ids=torch.arange(len(a),device=a.device)
    moved=b!=a
    positive=moved&(z["won"]==0)&(r[ids,b]>0)
    if mode=="first":
        earliest=torch.full((960,),len(ids),dtype=torch.long,device=a.device)
        earliest.scatter_reduce_(0,z["index"],torch.where(moved,ids,len(ids)),reduce="amin")
        positive=positive&(ids==earliest[z["index"]])
    if mode=="all":return d,torch.ones_like(r[:,0]),int(moved.sum())
    assert mode in ("first","any") and positive.any()
    w=torch.where(positive,scale*r[ids,b],1.)
    return d*positive[:,None],w,int(positive.sum())

def solve(h,delta,weight):
    x=h.double()
    y=delta.double()
    w=weight[:,None].double()
    a=x.T@(w*x)/len(x)+RIDGE*torch.eye(x.shape[1],dtype=x.dtype,device=x.device)
    b=x.T@(w*y)/len(x)
    slope=torch.linalg.solve(a,b)
    assert torch.isfinite(slope).all() and torch.allclose(a@slope,b,atol=1.e-7)
    return slope.float()

def fold(net,slope):
    net.head[2].weight+=slope[:-1].T
    net.head[2].bias+=slope[-1]

def problem(z,data,peers,k,mode,keep):
    delta,w,_=target(z,data,peers[k],mode,64.)
    n=int(((peers[k].argmax(1)!=z["action"])&keep).sum()) if mode=="all" else int(((w>1)&keep).sum())
    return delta[keep],w[keep],n

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z,data,peers=dataset()
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    x=z["head"]
    keep=z["index"]%5!=0
    assert len(torch.unique(z["index"][keep]))==768
    h=features(net,x)
    q=net.head(x)
    assert torch.equal(q.argmax(1),z["action"])
    checks={}
    for arm,(k,mode,t)in ARMS.items():
        delta,w,n=problem(z,data,peers,k,mode,keep)
        assert delta.shape[0]==int(keep.sum())and (w>0).all()and n>0
        if mode=="any":
            assert (z["won"][keep][w>1]==0).all() and not delta[w==1].any()
        sim=solve(h[keep],delta,w)*t
        copy=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
        fold(copy,sim)
        for key,v in copy.state_dict().items():
            if not key.startswith("head.2."):assert torch.equal(v,net.state_dict()[key])
        assert torch.allclose(copy.head(x),q+h@sim,atol=3.e-5)
        def loss(u):
            return float((w[:,None]*(h[keep]@u-delta).square()).sum()/len(delta)+RIDGE*u.square().sum())
        before=loss(torch.zeros_like(sim))
        after=loss(sim)
        assert 0<after<before
        checks[arm]=dict(n=n,before=before,after=after)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),folded=True,checks=checks,fit=768,other=192))
    print({k:v["n"]for k,v in checks.items()},flush=True)

@torch.inference_mode()
def nominate():
    z,data,peers=dataset()
    z={k:v.cuda() for k,v in z.items()}
    data=tuple(v.cuda()for v in data)
    peers={k:v.cuda()for k,v in peers.items()}
    keep=z["index"]%5!=0
    results=[]
    for tag in ["direct"]+list(ARMS):
        step=int(tag!="direct")
        folder=OUT/tag/str(step)
        cfg=dict(arm=tag,budget=step,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
        if step:
            k,mode,t=ARMS[tag]
            delta,w,count=problem(z,data,peers,k,mode,keep)
            assert count==read(OUT/"check.json")["checks"][tag]["n"]
            h=features(net,z["head"])
            slope=solve(h[keep],delta,w)*t
            expected=net.head(z["head"])+h@slope
            fold(net,slope)
            actual=net.head(z["head"])
            assert torch.allclose(actual,expected,atol=3.e-5)
            predicted=greedy(actual,data[0],z["index"],data[2])
            course.register(folder/"fit.json",dict(updated=step,device=str(slope.device),n=count,
                    norm=float(slope.norm()),fit_wins=int((predicted[torch.arange(960,device=predicted.device)%5!=0]>0).sum()),
                    other_wins=int((predicted[::5]>0).sum()),proxy_wins=int((predicted>0).sum()),proxy_reward=float(predicted.mean())))
        s=head.evaluate(net,folder,cfg)
        if not step:assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
        results.append(dict(arm=tag,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],
                   **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in results}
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
