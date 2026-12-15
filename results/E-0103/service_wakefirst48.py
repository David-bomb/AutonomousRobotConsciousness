"""Выбор сдвигов при первом ходе с продолжением сетью all7 фазы 163."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import policy,state,TARGET,ONLINE
from service_postwake48 import verified,OUT as TRIAL,SOURCE,source
from service_postcredit48_v2 import data_of,BANK
from frontier_data import FOLDER

OUT=HERE/"wakefirst48"
PREVIOUS="wakecredit48"
ONLINE_COLS=[623]
GROUPS={"first":head.UNITS,"all":list(range(128))}
SCALES=(.005,.01,.02,.03,.04,.05,.075,.1,.15,.2,.3,.4,.6,.8,1.,1.5,2.)
STEPS=(1,4,8)
CHUNK=64
ARMS={layer+tag+mode:(group,rot,protect)for layer,group in GROUPS.items()
      for tag,rot in (("native",1),)for mode,protect in (("safe",True),("free",False))}

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_postwake48.py","service_start48_training.py","service_start48.py","service_postcredit48_v2.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(TRIAL/"result.json"),later=digest(TRIAL/"returns.npy"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        groups=GROUPS,arms=ARMS,steps=STEPS,scales=SCALES,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Only change the weights on the ordinary missing-previous-action column 623 in W0. This preserves the complete continuation policy for every possible state after an attempted move, independently of collisions. Thus all eight measured initial returns for each of the 960 native starts for the all7 policy remain valid under any proposed shift. Greedily add distinct neuron offsets maximizing actual returns of selected actions. Compare 16 or 128 candidates, native orientation only, with or without a hard preservation constraint for initial winners on the 768-parent training subset. Tie break by wins, losses, changes and smaller shift. Report other 192 without fitting. Include original control and each distinct first/fourth/eighth or last improvement. Restrict pooled GRPO likewise to column 623. Check invariant after each branch. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def data(device):
    z,(a,b,reward),_=verified()
    first=z["step"]==0
    actions=a[first]
    values=reward[first].clone()
    outcomes=reward[torch.arange(len(a)),a]
    totals=outcomes.new_zeros(960).scatter_add_(0,z["index"],outcomes)
    assert (totals>0).sum()==387 and torch.equal(z["index"][first],torch.arange(960))
    values[torch.arange(960),actions]=totals
    _,tapes=source()
    assert torch.allclose(totals,torch.tensor([s["actual_return"]for s in tapes]))
    g=dict(action=actions,head=z["head"][first],q=z["q"][first],rewards=values)
    x=g["head"].to(device)
    assert (x[:,623]==1.).all()
    net=policy(SOURCE/"weights.pt",device).requires_grad_(False)
    q=net.head(x)
    a=g["action"].to(device)
    r=g["rewards"].to(device)
    idx=torch.arange(len(x),device=device)
    assert torch.allclose(q,g["q"].to(device),atol=2.e-5)and torch.equal(q.argmax(1),a)
    assert r.shape==(960,8)and ((r==0)|((r>=.85)&(r<=1))).all()
    native=idx>=0
    use=idx%5!=0
    assert use.sum()==768 and (~use).sum()==192
    return dict(x=x,a=a,r=r,q=q,h=net.head[0](x),w=net.head[2].weight.T.contiguous(),
                fit={1:use},base=r[idx,a],native=native,unused=~use)

def stats(z,pred,keep):
    choice=pred.argmax(2)
    returns=z["r"].unsqueeze(0).expand(len(choice),-1,-1).gather(2,choice[:,:,None])[:,:,0]
    new=returns[:,keep]
    changes=choice[:,keep]!=z["a"][None,keep]
    original=z["base"][None,keep]>0
    return torch.stack([new.double().sum(1),(new>0).sum(1),-((new==0)&original).sum(1),-changes.sum(1)],dim=1)

def candidates(z,q,cases):
    dev=q.device
    nodes=torch.tensor([k for k,g in cases],device=dev)
    delta=q.new_tensor([g for k,g in cases])
    h=z["h"][:,nodes].T
    return q[None]+((h+delta[:,None]).relu()-h.relu())[:,:,None]*z["w"][nodes,None,:]

def synth(steps,device):
    net=policy(SOURCE/"weights.pt",device).requires_grad_(False)
    assert len({k for k,g in steps})==len(steps)
    for k,g in steps:net.head[0].weight[k,623]+=g
    return net

def audit(z,net):
    now=net.head(z["x"])[None]
    return {f"{key}-{part}":stats(z,now,keep)[0].tolist()
            for key,allrows in (("native",z["native"]),)
            for part,keep in (("fit",allrows&~z["unused"]),("unused",allrows&z["unused"]))}

def best(z,q,steps,options,fit,protected):
    choices=[(k,v*sign)for v in SCALES for sign in (-1,1)for k in options if all(prev!=k for prev,_ in steps)]
    records=[]
    for j in range(0,len(choices),CHUNK):
        trial=choices[j:j+CHUNK]
        vals=stats(z,candidates(z,q,trial),fit).tolist()
        records+=vals
    eligible=[j for j,v in enumerate(records)if not protected or v[2]==0]
    key=lambda k:(records[k],-abs(choices[k][1]))
    shortlist=sorted(eligible,key=key,reverse=True)[:12]
    top=stats(z,q[None],fit)[0].tolist()
    exact=[]
    for k in shortlist:
        if records[k]<=top:break
        net=synth(steps+[choices[k]],q.device)
        pred=net.head(z["x"])
        result=stats(z,pred[None],fit)[0].tolist()
        exact.append([k,result])
        if result>top and (not protected or result[2]==0):
            return choices[k],pred,dict(cases=choices,counts=records,verified=exact)
    return None,None,dict(cases=choices,counts=records,verified=exact)

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=data("cpu")
    old,(_,_,r),_=verified()
    x=old["head"][old["step"]>0]
    assert len(x)==read(TRIAL/"result.json")["counts"]["states"]-960 and (x[:,623]==0).all()
    initial=synth([],"cpu")
    ref=initial.head(x)
    assert torch.equal(ref.argmax(1),old["action"][old["step"]>0])
    cases=[(k,v)for k,v in zip([0,5,7,10,30,110,127],[-1.,.04,.05,.5,1.5,-.4,-2.],strict=True)]
    q=z["q"]
    error=0.
    for i,case in enumerate(cases,1):
        pred=candidates(z,q,[case])[0]
        net=synth(cases[:i],"cpu")
        now=net.head(z["x"])
        assert torch.allclose(pred,now,rtol=0.,atol=2.e-5) and torch.equal(net.head(x),ref)
        error=max(error,float((pred-now).abs().max()))
        with patch.object(window,"COLUMNS",ONLINE_COLS):assert window.diff(state(SOURCE),net.state_dict())==i
        q=now
    measures=audit(z,initial)
    assert sum(measures[k][1] for k in ("native-fit","native-unused"))==387
    for rot in (1,):
        for safe in (False,True):
            t,Q,trace=best(z,z["q"],[],GROUPS["first"][:3],z["fit"][rot],safe)
            if t:
                lst=stats(z,Q[None],z["fit"][rot])[0].tolist()
                assert lst==trace["verified"][-1][1] and (not safe or lst[2]==0)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),before=measures,
        error=error,continuation=len(x),unchanged_after_any_move=True,shifts=cases))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z=data("cuda")
    picks={"direct":[]}
    histories={}
    known={tuple():"direct"}
    for arm,(columns,rot,protected)in ARMS.items():
        trace=OUT/"scores"/(arm+".json")
        if not trace.exists():
            steps=[]
            q=z["q"]
            rounds=[]
            for _ in range(max(STEPS)):
                pair,proposed,t=best(z,q,steps,columns,z["fit"][rot],protected)
                rounds.append(t)
                if pair is None:break
                steps.append(pair)
                q=proposed
            course.register(trace,dict(registration=digest(OUT/"registration.json"),steps=steps,rounds=rounds))
        res=read(trace)
        assert res["registration"]==digest(OUT/"registration.json")
        steps=res["steps"]
        histories[arm]=dict(trace=digest(trace),selected={})
        for n in sorted(set([k for k in STEPS if k<=len(steps)]+[len(steps)])):
            key=tuple(sorted((k,g)for k,g in steps[:n]))
            if key not in known:
                known[key]=arm+str(n)
                picks[known[key]]=steps[:n]
            histories[arm]["selected"][str(n)]=known[key]
    course.register(file,dict(paths=histories,picks=picks,registration=digest(OUT/"registration.json")))
    return read(file)

@torch.inference_mode()
def nominate():
    control=screening()
    assert control["registration"]==digest(OUT/"registration.json")
    results=[]
    z=data("cuda")
    for tag,rec in control["picks"].items():
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=rec,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=synth(rec,"cuda")
        changed=window.diff(state(SOURCE),{k:v.cpu() for k,v in net.state_dict().items()})
        assert changed==len(rec)
        report=audit(z,net)
        s=head.evaluate(net,folder,cfg)
        if tag=="direct":assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=rec,train=report,
                       **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    nominees={f'{OUT.name}-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def online(tag,p,b,seed):
    s=head.online(tag,p,b,seed)
    if TARGET.exists():return s
    path=HERE/"runs"/f"grpo-g4-{tag}-s{seed}-elite-transfer"/str(b)
    changed=window.diff(state(SOURCE),state(path))
    assert changed<=128
    return dict(**s,first_weights_changed=changed)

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
