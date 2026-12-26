"""Поиск по измеренной награде после первой замены методом кросс-энтропии."""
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

OUT=HERE/"cem48"
PREVIOUS="wake48"
ONLINE_COLS=PARAMS["service"]
SCALES={"near":.008,"normal":.032,"wide":.10}
FAMILIES=("angle","turn","joint")
N=96
K=12
ROUNDS=12
CHUNK=4
EMA=.75

def matrix(family):
    base=design("angle")
    turn=base[:,:8,:5]
    if family=="angle":return COLUMNS,base
    if family=="turn":return list(range(615,623)),turn
    assert family=="joint"
    v=torch.tensor([m.value for m in MOVES],dtype=torch.float32)
    y=torch.zeros((8,34,22))
    y[:,:24,:15]=base
    y[:,24:32,15:20]=turn
    unit=torch.nn.functional.normalize(v,dim=1)
    y[:4,-2:,20]=unit[:4]
    y[4:,-2:,21]=unit[4:]
    return COLUMNS+list(range(615,623))+[546,547],y

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_radial47.py","service_symmetry47.py","service_wake48.py","service_lesson48.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        families=FAMILIES,scales=SCALES,population=N,elite=K,rounds=ROUNDS,chunk=CHUNK,ema=EMA,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Cross-entropy method on 768/960 native training parents. Score by measured reward of first different command followed by original agent; unmeasured changes get no credit. Preserve original terminal reward on unchanged trajectories. Fit the ReLU projection and the population on the same 768 parents. Use remaining 192 only as diagnostic. Perturb coefficients of angle between action and walls/stations, action and previous command, or jointly including projection on observed goal displacement. Initialize with antithetic zero-mean Gaussian noise. Update diagonal Gaussian by top 12/96 of each generation, smoothing 75%, clip +/-3 initial standard deviations. Retain best single sample per subspace and scale plus unchanged network. Refit no other weights until authentic GRPO. Usual two budgets and confirmation at >48.")
    course.register(OUT/"registration.json",spec)

def prepare(device):
    z,(a,b,r)=load()
    net=policy(SOURCE/"weights.pt",device).requires_grad_(False)
    x=z["head"].to(device)
    fit=z["index"].to(device)%5!=0
    assert int(torch.count_nonzero(fit&(x[:,623]>0)))==768
    # The original projection helper uses CPU float64, including its identity check.
    # Retain exactly that projection and move it once for CUDA candidate scoring.
    cpu_net=net if x.device.type=="cpu" else policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    _,project=basis(cpu_net,z["head"][fit.cpu()])
    project=project.to(x.device)
    h=net.head[0](x)
    q=net.head(x)
    assert torch.equal(q.argmax(1),a.to(device))
    return dict(x=x,h=h,proj=project,q=q,a=a.to(device),r=r.to(device),idx=z["index"].to(device),net=net)

def directions(z,family):
    cols,t=matrix(family)
    d=z["proj"] @ t.to(z["h"].device).flatten(1)
    return cols,d.reshape(128,len(cols),-1)

def predict(z,cols,d,g):
    delta=(d.flatten(0,1)@g.T).T.reshape(len(g),128,len(cols))
    extra=z["x"][:,cols]
    H=torch.baddbmm(z["h"].unsqueeze(0),extra.expand(len(g),-1,-1),delta.transpose(1,2))
    return z["net"].head[2](H.relu_()),delta

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=prepare("cpu")
    baseline,_=measured(z,z["q"][None])
    checks={}
    for family in FAMILIES:
        cols,d=directions(z,family)
        assert len(cols)==len(set(cols))
        assert torch.linalg.matrix_rank(d.flatten(0,1))==d.shape[-1]
        g=torch.linspace(-.04,.04,d.shape[-1])
        q,delta=predict(z,cols,d,torch.stack([g,-g,g*0]))
        assert torch.allclose(q[2],z["q"],atol=2.e-5) and torch.equal(q[2].argmax(1),z["a"])
        stats,R=measured(z,q)
        net=policy(SOURCE/"weights.pt","cpu")
        net.head[0].weight[:,cols]+=delta[0]
        direct=net.head(z["x"])
        err=float((direct-q[0]).abs().max())
        assert err<2.e-5 and (stats[:2,3]<0).all()
        assert torch.equal(R[0],greedy(q[0],z["a"],z["idx"],z["r"]))
        assert torch.equal(stats[2],baseline[0])
        checks[family]=dict(features=len(cols),dims=d.shape[-1],error=err,plus=stats[0].tolist(),minus=stats[1].tolist())
    gpu=prepare("cuda")
    assert torch.equal(gpu["proj"].cpu(),z["proj"])
    assert torch.equal(gpu["q"].argmax(1).cpu(),z["a"])
    for family in FAMILIES:
        cols,d=directions(gpu,family)
        g=torch.linspace(-.04,.04,d.shape[-1],device=d.device)
        pred,delta=predict(gpu,cols,d,torch.stack([g,-g,g*0]))
        stats,_=measured(gpu,pred)
        assert torch.equal(stats[2].cpu(),baseline[0])
        probe=policy(SOURCE/"weights.pt","cuda")
        probe.head[0].weight[:,cols]+=delta[0]
        diff=float((probe.head(gpu["x"])-pred[0]).abs().max())
        assert diff<2.e-5
        checks[family]["cuda_error"]=diff
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),baseline=baseline[0].tolist(),checks=checks,fit=768,unused=192))
    print(read(OUT/"check.json"),flush=True)

def optimize(z,family,sd):
    cols,d=directions(z,family)
    device=d.device
    rng=torch.Generator(device=device).manual_seed(SEED)
    mean=d.new_zeros(d.shape[-1])
    std=mean+sd
    history=[]
    best=None
    for t in range(ROUNDS):
        noise=torch.randn((N//2,len(mean)),generator=rng,device=device)
        g=(mean+torch.cat([noise,-noise])*std).clamp(-3*sd,3*sd)
        vals=[]
        for chunk in g.split(CHUNK):
            q,delta=predict(z,cols,d,chunk)
            stats,_=measured(z,q)
            vals.append(stats)
        scores=torch.cat(vals).tolist()
        samples=g.tolist()
        ranking=sorted(range(N),key=lambda j:scores[j][:4],reverse=True)
        elite=g[ranking[:K]]
        mean.lerp_(elite.mean(0),EMA)
        std.lerp_(elite.std(0,unbiased=False).clamp(min=sd*.05),EMA)
        rec=dict(iteration=t,scores=scores,samples=samples,mean=mean.tolist(),std=std.tolist(),elite=ranking[:K])
        history.append(rec)
        j=ranking[0]
        if best is None or scores[j][:4]>best["fit"]:
            best=dict(family=family,sd=sd,fit=scores[j][:4],hold=scores[j][-1],gain=samples[j],iteration=t)
    return dict(best=best,history=history)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z=prepare("cuda")
    before,_=measured(z,z["q"][None])
    paths={}
    picks={"direct":None}
    for size,sd in SCALES.items():
        for family in FAMILIES:
            tag=family+size
            trial=OUT/f"search-{tag}.json"
            if not trial.exists():
                result=optimize(z,family,sd)
                result["registration"]=digest(OUT/"registration.json")
                course.register(trial,result)
            result=read(trial)
            assert result["registration"]==digest(OUT/"registration.json")
            picks[tag]=result["best"]
            paths[tag]=digest(trial)
            print(tag,picks[tag]["fit"],picks[tag]["hold"],flush=True)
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
        if rec is not None:
            cols,d=directions(z,rec["family"])
            q,delta=predict(z,cols,d,d.new_tensor([rec["gain"]]))
            net.head[0].weight[:,cols]+=delta[0]
            assert torch.allclose(net.head(z["x"]),q[0],atol=2.e-5)
        current=net.head(z["x"])
        with patch.object(window,"COLUMNS",cols if rec else []):
            changed=window.diff({k:v.cpu() for k,v in state(SOURCE).items()},{k:v.cpu() for k,v in net.state_dict().items()})
        assert (tag=="direct")== (changed==0)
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
