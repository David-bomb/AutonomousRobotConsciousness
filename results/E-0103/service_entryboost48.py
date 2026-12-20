"""Направление к видимой станции. Две координаты поиска, отдельно заправки и мастерские."""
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

from service_wake48 import measured
from service_radial47 import basis, MOVES
from service_symmetry47 import design,COLUMNS

from service_post48 import rows_of
import measure

OUT=HERE/"entryboost48"
PREVIOUS="oneunit48"
ONLINE_COLS=PARAMS["service"]
COLS=COLUMNS[8:]
FAMILIES=("same","fan","cos")
GRID=[-1.,-.8,-.6,-.5,-.4,-.3,-.25,-.2,-.15,-.125,-.1,-.075,-.05,-.025,0.,.025,.05,.075,.1,.125,.15,.2,.25,.3,.4,.5,.6,.8,1.]
RIDGE=.0001
CHUNK=6

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_radial47.py","service_symmetry47.py","service_wake48.py","service_lesson48.py","measure.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        families=FAMILIES,grid=GRID,ridge=RIDGE,features=COLS,limit=.15,chunk=CHUNK,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Only two signed search coefficients for a station in the eight observed surrounding cells, one per type. Three angular bases on existing W0: exact relative direction, adjacent direction with half weight, or cosine. Project through active ReLU pattern on train at observed stations by ridge. Fit only on 768/960 training parents, choose best first-deviation estimate separately up to and above a radius of 0.15. Compare to actual full greedy training outcomes including the 192 remaining parents. Reassess unchanged leader and all six selected weights with genuine GRPO. No modification of inference. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def prepare(device):
    z,(a,b,r)=load()
    net=policy(SOURCE/"weights.pt",device).requires_grad_(False)
    x=z["head"].to(device)
    h=net.head[0](x)
    q=net.head(x)
    assert torch.equal(q.argmax(1),a.to(device))
    seen=x[:,COLS].sum(1)>0
    idx=z["index"].to(device)
    fit=(idx%5!=0)&seen
    gate=(h[fit]>0).double()
    w=net.head[2].weight.double()
    gram=(gate.T@gate/len(gate))*(w.T@w)
    target=gate.mean(0)[:,None]*w.T
    mat=gram+RIDGE*torch.eye(len(gram),device=device,dtype=gram.dtype)
    p=torch.linalg.solve(mat,target)
    assert torch.allclose(mat@p,target,atol=1.e-9)
    return dict(x=x,h=h,proj=p.float(),q=q,a=a.to(device),r=r.to(device),idx=idx,net=net,seen=seen)

def directions(z,family):
    angular=design("angle")[:,:8,:5].to(z["x"].device)
    weights={"same":[1.,0.,0.,0.,0.],"fan":[1.,.5,0.,0.,0.],"cos":[1.,.5**.5,0.,-.5**.5,-1.]}
    target=angular@angular.new_tensor(weights[family])
    d=z["x"].new_zeros((128,16,2))
    d[:,:8,0]=z["proj"]@target
    d[:,8:,1]=z["proj"]@target
    return d

def predict(z,d,g):
    delta=(d.flatten(0,1)@g.T).T.reshape(len(g),128,len(COLS))
    keep=z["seen"]
    extra=z["x"][keep][:,COLS]
    h=torch.baddbmm(z["h"][keep].unsqueeze(0),extra.expand(len(g),-1,-1),delta.transpose(1,2))
    q=z["q"].expand(len(g),-1,-1).clone()
    q[:,keep]=z["net"].head[2](h.relu_())
    return q,delta

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=prepare("cpu")
    baseline,_=measured(z,z["q"][None])
    checks={}
    for family in FAMILIES:
        d=directions(z,family)
        assert len(set(COLS))==16 and d.shape==(128,16,2)
        assert not d[:,:8,1].any() and not d[:,8:,0].any()
        q,delta=predict(z,d,d.new_tensor([[.2,-.2],[-.2,.2],[0.,0.]]))
        assert torch.allclose(q[2],z["q"],atol=2.e-5) and torch.equal(q[2].argmax(1),z["a"])
        stats,R=measured(z,q)
        net=policy(SOURCE/"weights.pt","cpu")
        net.head[0].weight[:,COLS]+=delta[0]
        direct=net.head(z["x"])
        err=float((direct-q[0]).abs().max())
        assert err<2.e-5 and (stats[:2,3]<0).all()
        assert torch.equal(direct[~z["seen"]],z["q"][~z["seen"]])
        assert torch.equal(R[0],greedy(q[0],z["a"],z["idx"],z["r"]))
        assert torch.equal(stats[2],baseline[0])
        checks[family]=dict(error=err,plus=stats[0].tolist(),minus=stats[1].tolist())
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),baseline=baseline[0].tolist(),checks=checks,
        fit=768,unused=192,seen=int(z["seen"].sum()),other_inputs_unchanged=True))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z=prepare("cuda")
    before,_=measured(z,z["q"][None])
    paths={}
    picks={"direct":None}
    points=[(x,y)for x in GRID for y in GRID if x!=0. or y!=0.]
    for family in FAMILIES:
        d=directions(z,family)
        items=[]
        for start in range(0,len(points),CHUNK):
            cases=points[start:start+CHUNK]
            q,delta=predict(z,d,d.new_tensor(cases))
            stats,_=measured(z,q)
            for pair,s in zip(cases,stats.tolist(),strict=True):
                items.append(dict(family=family,gain=pair,fit=s[:4],hold=s[4],radius=max(map(abs,pair))))
        paths[family]=items
        for arm,small in (("near",True),("far",False)):
            picks[family+arm]=max((p for p in items if (p["radius"]<=.15)==small),key=lambda p:(p["fit"],-p["radius"]))
    course.register(file,dict(paths=paths,picks=picks,before=before[0].tolist(),registration=digest(OUT/"registration.json")))
    return read(file)

def full_train(net,folder,z,q):
    native,rows,tapes,_=rows_of(0)
    assert all("train" in t["name"] for t in rows)
    dest=folder/"train-replay"
    with patch.object(course,"note",measure.event):
        course.evaluate(net,rows,dest,folder/"weights.pt")
    current={x["name"]:x for x in read(dest/"rides.json")}
    assert len(current)==len(rows)
    _,r=measured(z,q[None])
    before=torch.tensor([p["success"]for p in tapes])
    actual=torch.tensor([current[t["name"]]["success"]for t in tapes])
    pred=(r[0].cpu()>0).int()
    assert before.sum()==373
    if folder.parent.name=="direct":assert all(current[p["name"]]==p for p in tapes)
    def stat(mask):
        return dict(n=int(mask.sum()),prior=int(before[mask].sum()),estimated=int(pred[mask].sum()),actual=int(actual[mask].sum()),
            plus=int(((actual>before)&mask).sum()),minus=int(((actual<before)&mask).sum()),mismatch=int(((pred!=actual)&mask).sum()))
    train=torch.arange(len(rows))%5!=0
    out=dict(fit=stat(train),other=stat(~train),total=stat(train|~train),commands=sum(p["steps"] for p in current.values()),
             tape=digest(dest/"rides.json"),weights=digest(folder/"weights.pt"))
    course.register(dest/"comparison.json",out)
    return out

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
        if rec is not None:
            cols=COLS
            d=directions(z,rec["family"])
            q,delta=predict(z,d,d.new_tensor([rec["gain"]]))
            net.head[0].weight[:,cols]+=delta[0]
            assert torch.allclose(net.head(z["x"]),q[0],atol=2.e-5)
        current=net.head(z["x"])
        with patch.object(window,"COLUMNS",cols if rec else []):
            changed=window.diff({k:v.cpu() for k,v in state(SOURCE).items()},{k:v.cpu() for k,v in net.state_dict().items()})
        assert (tag=="direct")== (changed==0)
        stats,_=measured(z,current[None])
        s=head.evaluate(net,folder,cfg)
        checked=full_train(net,folder,z,current)
        if tag=="direct":assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=rec,checked=checked,proxy=stats[0].tolist(),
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
