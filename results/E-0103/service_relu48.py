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
from service_lesson48 import PARAMS
from service_linear48 import verified,collapse,details,OUT as LINEAR,inputs
import service_compact48 as compact
from frontier_data import FOLDER

OUT=HERE/"relu48"
PREVIOUS="votefit48"
ONLINE_COLS=PARAMS["service"]
OPTIONS=verified()
DONORS={p["arm"]:p["step"] for p in read(compact.OUT/"nominations.json")["nominees"].values() if p["arm"] in compact.ARMS}
assert set(DONORS)==set(compact.ARMS)
ARMS={name+mode:(name,mode) for mode in [""]+list(DONORS) for name in OPTIONS}

def receipt(mode):
    return compact.OUT/mode/str(DONORS[mode])/"fit.json"

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_start48_training.py","service_linear48.py","service_compact48.py",
            "service_postcredit48_v2.py","service_lesson48.py","service_symmetry47.py","service_head_training.py",
            "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=[digest(BANK/str(i)/"result.json")for i in (0,1)],linear=digest(LINEAR/"result.json"),
        source_selection=digest(compact.OUT/"nominations.json"),donors={k:digest(receipt(k)) for k in DONORS},
        units=OPTIONS,arms=ARMS,train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        columns=ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Isolate the cost of the first-command compression in 168. Keep all sixteen starting units intact. Replace the contributions of 12 or 16 mostly linear hidden units by eight shifted affine rows. Three fold-only controls, direct control and transfer of the six angular corrections learned in phase 168, only for the four axial actions when four slots are available. No further fitting during preparation. Compare actions on 88226 public train inputs with the original and the corresponding fold. Re-evaluate the ordinary Navigator in the simulator, then paired GRPO on service columns. No auxiliary policy. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

@torch.no_grad()
def transfer(net,spare,mode,x):
    fit=read(receipt(mode))
    theta=x.new_tensor(fit["coefficients"])
    sign=compact.ARMS[mode][1]
    d=compact.channels(x.device)
    m=len(spare)
    q=net.head(x)
    out=(d@theta)[:m]
    expected=q.clone()
    extra=torch.relu(x@out[:,:627].T+out[:,-1]-10.*x[:,623:624])
    assert not extra[:3840].any()
    expected[:,:m]+=sign*extra
    net.head[0].weight[spare]=out[:,:627]
    net.head[0].weight[spare,623]-=10.
    net.head[0].bias[spare]=out[:,-1]
    net.head[2].weight[:,spare]=sign*torch.eye(8,device=x.device)[:,:m]
    actual=net.head(x)
    assert torch.allclose(actual,expected,atol=2.e-5,rtol=0.)
    assert torch.equal(actual[:3840],q[:3840])
    return dict(arm=mode,step=DONORS[mode],maximum=float((actual-expected).abs().max()),
        changed=int((actual.argmax(1)!=q.argmax(1)).sum()))

def validate(net,ref,take):
    for k,W in ref.state_dict().items():
        v=net.state_dict()[k]
        assert torch.isfinite(v).all()
        diff=W!=v
        if k in ("head.0.weight","head.0.bias"):diff[take]=False
        if k=="head.2.weight":diff[:,take]=False
        if k!="head.2.bias":assert not diff.any()

def create(x,ref,arm):
    net=policy(SOURCE/"weights.pt",x.device).requires_grad_(False)
    if arm=="direct":return net,dict()
    name,mode=ARMS[arm]
    take=OPTIONS[name]
    spare=collapse(net,take)
    report=details(ref,net,x,take)
    if mode:report["transfer"]=transfer(net,spare,mode,x)
    validate(net,ref,take)
    return net,report

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    x=inputs("cpu")
    ref=policy(SOURCE/"weights.pt","cpu")
    checks={}
    for arm in ARMS:
        _,p=create(x,ref,arm)
        assert p["mismatch"]==read(LINEAR/"result.json")["checks"][ARMS[arm][0]]["mismatch"]
        checks[arm]=p
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),frozen=True,checks=checks,n=len(x)))
    print({k:(p["mismatch"],p.get("transfer",{}).get("changed",0))for k,p in checks.items()},flush=True)

@torch.inference_mode()
def nominate():
    x=inputs("cuda")
    ref=policy(SOURCE/"weights.pt","cuda")
    results=[]
    for tag in ["direct"]+list(ARMS):
        step=0
        folder=OUT/tag/str(step)
        cfg=dict(arm=tag,budget=step,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net,report=create(x,ref,tag)
        course.register(folder/"fit.json",report)
        s=head.evaluate(net,folder,cfg)
        if tag=="direct":assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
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
