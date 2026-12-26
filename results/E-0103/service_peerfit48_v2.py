"""Перенос оценок успеха двух доноров на сохранённые признаки Navigator фазы 144."""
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
from service_peer_logits48 import OUT as PEERS
from service_merge48 import greedy
from service_lesson48 import PARAMS
from frontier_data import FOLDER

OUT=HERE/"peerfit48b"
PREVIOUS="bias48b"
ONLINE_COLS=PARAMS["service"]
METHODS=("sapo","grpo")
RIDGE=.0001
ARMS={f"{k}{mode}{w}":(k,mode,w) for mode,scales in (("all",[1]),("first",[64,1024]),("any",[64,1024])) for w in scales for k in METHODS}

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_peer_logits48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),peer=digest(PEERS/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        arms=ARMS,ridge=RIDGE,columns=ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Full train paired logit changes vs successful single deviations only. In selective arms force donor residual targets at the first differing action of the underlying training map or any differing decision on a failed original tape when that action has a physically successful continuation. Other states get zero targets and weight one. Weighted ridge fit on 128 penultimate ReLU features and intercept. One closed form update on CUDA per arm. Full architecture, no peers or selection at inference. Direct and all fits via identical GRPO, repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def dataset():
    z,data=load()
    result=read(PEERS/"result.json")
    assert result["registration"]==digest(PEERS/"registration.json")
    registration=read(PEERS/"registration.json")
    assert registration["actor"]==digest(SOURCE/"weights.pt")
    assert registration["train"]==digest(FOLDER/"train.json")
    hashes=read(BANK/"0/result.json")["files"]
    assert all(v==hashes[k]for k,v in registration["head"].items())
    arrays={k:[]for k in METHODS}
    for start in range(0,960,20):
        f=PEERS/f"{start:04d}.npz"
        assert result["files"][f.name]==digest(f)
        with np.load(f,allow_pickle=False)as arc:
            for k in arrays:arrays[k].append(torch.from_numpy(arc[k]))
    peers={k:torch.cat(v)for k,v in arrays.items()}
    for k,q in peers.items():
        assert q.shape==z["q"].shape and torch.isfinite(q).all()
        assert int((q.argmax(1)!=z["action"]).sum())==result["counts"][k]["different"]
    return z,data,peers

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

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z,data,peers=dataset()
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    x=z["head"]
    h=features(net,x)
    q=net.head(x)
    assert torch.equal(q.argmax(1),z["action"])
    checks={}
    for arm,(k,mode,scale)in ARMS.items():
        delta,w,n=target(z,data,peers[k],mode,scale)
        if mode=="first":assert n>0 and n<=960
        if mode!="all":
            assert (z["won"][w>1]==0).all()
            assert not delta[w==1].any()
        assert delta.shape==z["q"].shape and (w>0).all()
        sim=solve(h,delta,w)
        copy=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
        fold(copy,sim)
        for key,v in copy.state_dict().items():
            if not key.startswith("head.2."):assert torch.equal(v,net.state_dict()[key])
        assert torch.allclose(copy.head(x),q+h@sim,atol=3.e-5)
        def loss(u):
            return float((w[:,None]*(h@u-delta).square()).sum()/len(h)+RIDGE*u.square().sum())
        before=loss(torch.zeros_like(sim))
        after=loss(sim)
        assert 0<after<before
        checks[arm]=dict(n=n,before=before,after=after)
    for k in METHODS:assert checks[k+"first64"]["n"]<=checks[k+"any64"]["n"]
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),folded=True,checks=checks))
    print({k:v["n"]for k,v in checks.items()},flush=True)

@torch.inference_mode()
def nominate():
    z,data,peers=dataset()
    z={k:v.cuda() for k,v in z.items()}
    data=tuple(v.cuda()for v in data)
    peers={k:v.cuda()for k,v in peers.items()}
    results=[]
    for tag in ["direct"]+list(ARMS):
        step=int(tag!="direct")
        folder=OUT/tag/str(step)
        cfg=dict(arm=tag,budget=step,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
        if step:
            k,mode,scale=ARMS[tag]
            delta,w,count=target(z,data,peers[k],mode,scale)
            assert count==read(OUT/"check.json")["checks"][tag]["n"]
            h=features(net,z["head"])
            slope=solve(h,delta,w)
            expected=net.head(z["head"])+h@slope
            fold(net,slope)
            actual=net.head(z["head"])
            assert torch.allclose(actual,expected,atol=3.e-5)
            predicted=greedy(actual,data[0],z["index"],data[2])
            course.register(folder/"fit.json",dict(updated=step,device=str(slope.device),n=count,
                    norm=float(slope.norm()),proxy_wins=int((predicted>0).sum()),proxy_reward=float(predicted.mean())))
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
