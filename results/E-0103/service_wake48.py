"""Перенастройка 16 нейронов после первой команды на измеренных исходах train."""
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

OUT=HERE/"wake48"
PREVIOUS="pairs48"
ONLINE_COLS=PARAMS["service"]
GROUPS={"all":[list(range(8))],"kind":[list(range(4)),list(range(4,8))],"move":[[i] for i in range(8)]}
UNITS=head.UNITS
RATES=(.001,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.)
LEVELS=(1,3,8)
LIMIT=32

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),previous=digest(HERE/"dual46/registration.json") if (HERE/"dual46/registration.json").exists() else None,
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        groups=GROUPS,units=UNITS,rates=RATES,levels=LEVELS,shortlist=LIMIT,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="16 first-action units are silent on all observed later train states of 144. Shift only coefficients for previous actions, leaving the first logits fixed. Activation quantiles by all previous moves, axial vs diagonal, or individual previous move. Rank candidate shifts by measured greedy first deviation return in 4 of 5 deterministic train folds. Use best per unit/group, shortlist up to 32. Add one choice at a time by maximizing this same training estimate up to eight, report intermediate one/three/eight as available. The fifth fold estimates transfer within train and is not used in fitting the shifts. Actual GRPO on service columns. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def prepared(device):
    z,(a,b,r)=load()
    net=policy(SOURCE/"weights.pt",device).requires_grad_(False)
    x=z["head"].to(device)
    h=net.head[0](x)[:,UNITS]
    q=net.head(x)
    w=net.head[2].weight[:,UNITS].T.contiguous()
    step=z["step"].to(device)
    prev=x[:,615:623]
    assert torch.equal(prev.sum(1),(step>0).float())
    assert len(UNITS)==16 and not (h[step>0]>0).any()
    assert torch.equal(q.argmax(1),a.to(device))
    return dict(x=x,h=h,w=w,q=q,a=a.to(device),r=r.to(device),idx=z["index"].to(device),prev=prev,at=step==0)

def candidates(z,group):
    choices=[]
    keep=z["idx"]%5!=0
    for g,dirs in enumerate(GROUPS[group]):
        use=keep&(z["prev"][:,dirs].sum(1)>0)
        assert int(use.sum())>=16
        vals=-torch.quantile(z["h"][use],z["h"].new_tensor([1-r for r in RATES]),dim=0)
        for t,rate in enumerate(RATES):
            for j,u in enumerate(UNITS):
                choices.append(dict(g=g,dirs=dirs,rate=rate,unit=u,j=j,shift=float(vals[t,j])))
    return choices

def forward_step(z,Q,choices):
    # For one unit and one direction group, other choices on that unit use disjoint directions.
    j=torch.tensor([p["j"]for p in choices],device=Q.device)
    mask=Q.new_tensor([[int(k in p["dirs"])for k in range(8)]for p in choices])
    rate=Q.new_tensor([p["shift"]for p in choices])
    on=mask@z["prev"].T
    activation=torch.relu(z["h"][:,j].T+rate[:,None])*on
    return Q[None]+activation[:,:,None]*z["w"][j,None,:]

def measured(z,Q):
    idx,a,r=z["idx"],z["a"],z["r"]
    n=len(a)
    j=torch.arange(n,device=a.device)
    orig=r.new_zeros(960)
    orig.scatter_add_(0,idx,r[j,a])
    values=Q.argmax(2)
    first=torch.full((len(values),960),n,dtype=torch.long,device=a.device)
    first.scatter_reduce_(1,idx.expand(len(values),n),torch.where(values!=a[None],j[None],n),reduce="amin")
    safe=first.clamp(max=n-1)
    reward=torch.where(first<n,r[safe,values.gather(1,safe)],orig[None])
    fit=torch.arange(960,device=a.device)%5!=0
    score=reward[:,fit].double().sum(1)
    won=(reward[:,fit]>0).sum(1)
    loss=((reward[:,fit]==0)&(orig[None,fit]>0)).sum(1)
    hold=(reward[:,~fit]>0).sum(1)
    changed=(first[:,fit]<n).sum(1)
    return torch.stack([score,won,-loss,-changed,hold],dim=1),reward

def rate_group(z,q,choices):
    values=[]
    for j in range(0,len(choices),16):
        proposals=forward_step(z,q,choices[j:j+16])
        stats,_=measured(z,proposals)
        values+=stats.tolist()
    return [dict(candidate=c,fit=v[:4],unused_wins=int(v[-1]))for c,v in zip(choices,values,strict=True)]

def set_weights(net,choices):
    seen=set()
    for c in choices:
        u=c["unit"]
        assert UNITS[c["j"]]==u
        for d in c["dirs"]:
            assert (u,d)not in seen
            seen.add((u,d))
            net.head[0].weight[u,615+d]+=c["shift"]

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=prepared("cpu")
    q=z["q"]
    before,_=measured(z,q[None])
    checks={}
    for group in GROUPS:
        choices=candidates(z,group)
        assert len(choices)==len(GROUPS[group])*len(RATES)*16
        probes=[items for items in choices if items["rate"]==.2 and items["unit"]==UNITS[0]]
        v=q
        for c in probes:v=forward_step(z,v,[c])[0]
        net=policy(SOURCE/"weights.pt","cpu")
        set_weights(net,probes)
        pred=net.head(z["x"])
        assert torch.allclose(pred,v,atol=2.e-5)
        assert torch.equal(q[z["at"]],pred[z["at"]])
        truth=greedy(v,z["a"],z["idx"],z["r"])
        stats,meas=measured(z,v[None])
        assert torch.equal(meas[0],truth)
        checks[group]=dict(choices=len(choices),max_error=float((pred-v).abs().max()),post_changes=int((q.argmax(1)!=v.argmax(1)).sum()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,
        baseline=before[0].tolist(),first_unchanged=True,fit=768,unused=192))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z=prepared("cuda")
    before,_=measured(z,z["q"][None])
    paths={}
    picks={"direct":[]}
    for group in GROUPS:
        options=rate_group(z,z["q"],candidates(z,group))
        key=lambda item:(item["candidate"]["unit"],item["candidate"]["g"])
        best={}
        for p in options:
            k=key(p)
            if k not in best or p["fit"]>best[k]["fit"]:best[k]=p
        todo=[p["candidate"]for p in sorted(best.values(),key=lambda p:p["fit"],reverse=True)[:LIMIT]]
        seq=[]
        q=z["q"]
        prev=before[0,:4].tolist()
        for level in range(1,max(LEVELS)+1):
            if not todo:break
            winner=max(rate_group(z,q,todo),key=lambda p:p["fit"])
            if winner["fit"]<=prev:break
            prev=winner["fit"]
            seq.append(winner)
            chosen=winner["candidate"]
            todo.remove(chosen)
            q=forward_step(z,q,[chosen])[0]
            if level in LEVELS:picks[group+str(level)]=[p["candidate"]for p in seq]
        if seq and len(seq)not in LEVELS:picks[group+str(len(seq))]=[p["candidate"]for p in seq]
        paths[group]=dict(options=options,sequence=seq)
    course.register(file,dict(paths=paths,picks=picks,before=before[0].tolist(),registration=digest(OUT/"registration.json")))
    return read(file)

@torch.inference_mode()
def nominate():
    control=screening()
    assert control["registration"]==digest(OUT/"registration.json")
    results=[]
    z=prepared("cuda")
    for tag,rec in control["picks"].items():
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=rec,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda")
        set_weights(net,rec)
        current=net.head(z["x"])
        assert torch.equal(current[z["at"]],z["q"][z["at"]])
        with patch.object(window,"COLUMNS",list(range(615,623))):
            changed=window.diff({k:v.cpu() for k,v in state(SOURCE).items()},{k:v.cpu() for k,v in net.state_dict().items()})
        assert (tag=="direct")== (changed==0)
        assert changed<=128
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
