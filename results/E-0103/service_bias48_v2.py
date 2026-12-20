"""Влияние постоянных смещений выходов. Все варианты оцениваются по первому отличию на train."""
from pathlib import Path
import math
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
from service_peer_directions48 import OUT as PEERS
from frontier_data import FOLDER
from policy_impl import MOVES

OUT=HERE/"bias48b"
PREVIOUS="postcredit48b"
ONLINE_COLS=PARAMS["service"]
GRID=tuple(range(-16,17))
SCALE=.01
TAGS=("compass","axes","donors")
RINGS=((0,2),(2,6),(6,16))

def matrices():
    v=torch.tensor([m.value for m in MOVES],dtype=torch.float32)
    compass=-torch.nn.functional.normalize(v,dim=1).T
    axes=torch.tensor([[1.,-1.,1.,-1.,0.,0.,0.,0.],[-1.,-1.,-1.,-1.,1.,1.,1.,1.]])
    results=read(PEERS/"result.json")["donors"]
    donor=torch.tensor([results[k]["total"]["mean_shift"]for k in ("sapo","grpo")])
    donor/=donor.abs().max(1,keepdim=True).values
    return dict(compass=compass,axes=axes,donors=donor)

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_peer_directions48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),peer=digest(PEERS/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        matrices={k:v.tolist()for k,v in matrices().items()},grid=GRID,scale=SCALE,rings=RINGS,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Train-only grid selection over fixed output bias pairs: projections on compass axes, preference between vertical/horizontal or diagonal/axial, measured first-view mean logit changes of two peers. For each of 3 x 33 x 33 candidates use empirical reward at first different command followed by original agent; unsupported changes receive no credit. Preserve original terminal reward on unchanged trajectories. Always compare unmodified weights. In three non-overlapping magnitude rings take best train return, then most wins, fewest losses, smallest change, and separately best mean in 3x3 neighbourhood in full interior excluding origin. Apply selected bias to ordinary output layer before full physical evaluation. Online GRPO on service columns. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def estimate(z,data,offset):
    a,begin,r=data
    q=z["q"]
    task=z["index"]
    n=len(q)
    j=torch.arange(n,device=q.device)
    orig=r.new_zeros(960)
    orig.scatter_add_(0,task,r[j,a])
    values=(q[None]+offset[:,None,:]).argmax(2)
    first=torch.full((len(offset),960),n,dtype=torch.long,device=q.device)
    first.scatter_reduce_(1,task.expand(len(offset),n),torch.where(values!=a[None],j[None],n),reduce="amin")
    safe=first.clamp(max=n-1)
    reward=torch.where(first<n,r[safe,values.gather(1,safe)],orig[None])
    return reward,first

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z,data=load()
    offsets=[torch.zeros(8)]
    for label,D in matrices().items():
        assert D.shape==(2,8)and torch.linalg.matrix_rank(D)==2 and torch.isfinite(D).all()
        offsets.extend([D[0]*.05,D[1]*.03])
    offsets=torch.stack(offsets)
    values,first=estimate(z,data,offsets)
    assert (first[0]==len(z["q"])).all()and int((values[0]>0).sum())==373
    a,_,r=data
    for j,d in enumerate(offsets):
        alt=z["q"]+d
        expected=greedy(alt,a,z["index"],r)
        assert torch.equal(expected,values[j])
        for i in (0,1,100,905,959):
            ids=torch.where((z["index"]==i)&(alt.argmax(1)!=a))[0]
            assert first[j,i]==(ids[0].item() if len(ids) else len(a))
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    ref=net.head(z["head"])
    net.head[2].bias+=offsets[1]
    assert torch.allclose(net.head(z["head"]),ref+offsets[1],atol=2.e-5)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),combined=len(offsets),original=373,
        samples=len(z["head"]),matched=True,folded=True))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z,data=load()
    z={k:v.cuda() for k,v in z.items()if k in ("index","q")}
    data=tuple(v.cuda()for v in data)
    all_points={}
    picks={"direct":dict(label="direct",x=0,y=0,offset=[0.]*8)}
    for label,D in matrices().items():
        points=[(x,y)for x in GRID for y in GRID]
        offsets=torch.tensor(points,dtype=torch.float32)*SCALE@D
        baseline,_=estimate(z,data,offsets[points.index((0,0))][None].cuda())
        old=baseline>0
        assert int(old.sum())==373
        group={}
        for j in range(0,len(points),32):
            values,first=estimate(z,data,offsets[j:j+32].cuda())
            won=values>0
            stats=torch.stack([values.double().sum(1),won.sum(1),(won&~old).sum(1),(~won&old).sum(1),
                (first<len(z["q"])).sum(1)],dim=1).cpu().tolist()
            for u,items in enumerate(stats,j):
                x,y=points[u]
                group[x,y]=dict(label=label,x=x,y=y,offset=offsets[u].tolist(),score=items[0],wins=int(items[1]),added=int(items[2]),
                                 lost=int(items[3]),changes=int(items[4]),radius=max(abs(x),abs(y)))
        assert group[0,0]["changes"]==0 and group[0,0]["wins"]==373
        for (x,y),p in group.items():
            if p["radius"]<max(GRID):p["near"]=sum(group[x+i,y+j]["score"]for i in (-1,0,1)for j in (-1,0,1))/9
        def rank(p):
            return (p["score"],p["wins"],-p["lost"],-p["radius"],-abs(p["x"])-abs(p["y"]))
        choices=[]
        for lo,hi in RINGS:
            choices.append(max((p for p in group.values()if lo<p["radius"]<=hi),key=rank))
        stable=max((p for p in group.values() if 0<p["radius"]<max(GRID)),key=lambda p:(p["near"],rank(p)))
        if stable not in choices:choices.append(stable)
        for i,p in enumerate(choices):picks[label+str(i)]=p
        all_points[label]=list(group.values())
    course.register(file,dict(results=all_points,picks=picks,registration=digest(OUT/"registration.json")))
    return read(file)

def nominate():
    control=screening()
    assert control["registration"]==digest(OUT/"registration.json")
    results=[]
    for tag,rec in control["picks"].items():
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=rec,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
        net.head[2].bias+=net.head[2].bias.new_tensor(rec["offset"])
        s=head.evaluate(net,folder,cfg)
        if tag=="direct":assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=rec,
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
