"""GRPO на полных поездках. Градиент на подпространстве относительных углов."""
from pathlib import Path
import copy
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
from service_credit48 import load,SOURCE
from service_lesson48 import OUT as TRIAL,Lesson,LESSONS
from service_symmetry47 import design as symmetry,COLUMNS as WINDOW
import service_radial47 as base
import service_window_training as window
from service_window_training import state,TARGET
from frontier_data import FOLDER
from family_report import publish
import pooled_groups as pooled
import measure
import night

OUT=HERE/"angleonline48-v2"
STEPS=(2048,8192)
TEMPS=(.05,.25)
PARAMS={"plain":.000025,"slow":.00025,"fast":.001}
COLUMNS=WINDOW

def make_basis():
    z,_=load()
    net=base.policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    h,project=base.basis(net,z["head"])
    idx=symmetry("angle")
    d=torch.einsum("ha,ack->hck",project,idx)
    assert d.shape==(128,24,15) and torch.linalg.matrix_rank(d.reshape(-1,15))==15
    return d.contiguous()

class AngleAdam:
    def __init__(self,net,D,lr):
        self.w=net.head[0].weight
        self.D=D.to(self.w.device)
        self.w0=self.w.detach()[:,COLUMNS].clone()
        self.gain=torch.zeros(D.shape[-1],device=self.w.device,requires_grad=True)
        self.inner=torch.optim.Adam([self.gain],lr=lr)
        self.param_groups=self.inner.param_groups
        net.requires_grad_(False)
        self.w.requires_grad_(True)

    def zero_grad(self,set_to_none=True):
        self.w.grad=None
        self.inner.zero_grad(set_to_none=set_to_none)

    def project_grad(self):
        assert self.w.grad is not None
        self.gain.grad=(self.D.flatten(0,1).T@self.w.grad[:,COLUMNS].flatten()).detach()
        return self.gain.grad

    @torch.no_grad()
    def step(self):
        self.inner.step()
        self.w[:,COLUMNS]=self.w0+self.D@self.gain

    def state_dict(self):
        s=self.inner.state_dict()
        s["angles"]=self.gain.detach().clone()
        s["basis"]=digest(OUT/"basis.pt")
        return s

    @torch.no_grad()
    def load_state_dict(self,values):
        s=dict(values)
        assert s.pop("basis")==digest(OUT/"basis.pt")
        self.gain.copy_(s.pop("angles"))
        self.inner.load_state_dict(s)
        self.param_groups=self.inner.param_groups
        assert torch.equal(self.w[:,COLUMNS],self.w0+self.D@self.gain)

def update(learner):
    opt=learner.optim
    opt.project_grad()
    norm=torch.nn.utils.clip_grad_norm_([opt.gain],1.,error_if_nonfinite=True)
    opt.step()
    learner.updates+=1
    return float(norm)

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),selection=digest(TRIAL/"selection.json"),
        bank=digest(TRIAL/"registration.json"),train=digest(FOLDER/"train.json"),basis=digest(OUT/"basis.pt"),
        code={f:digest(HERE/f) for f in ("service_near48.py","service_credit48.py","service_symmetry47.py","service_radial47.py",
             "service_lesson48.py","service_window_training.py","night.py","objectives.py","pooled_groups.py")},
        lessons=LESSONS,params=PARAMS,temperature=TEMPS,G=4,starts=16,budgets=STEPS,columns=COLUMNS,epochs=2,
        design="Same native train starts, rewards, groups and seeds as 153. No pretraining. Compare all 3072 unrestricted coefficients for the wall, fuel and repair neighbours at 0.000025 to 15 shared angular coefficients at 0.00025 or 0.001 projected by the mean activation operator of 146. For constrained Adam the parameter gradient is D^T grad(W) before clipping in coefficient space. Restore gains, moments and ordinary net. Every rollout and evaluation runs the standard architecture with current weights. Repeat best and plain under the winning lesson and temperature at >48. Verify cutoff 50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    D=make_basis()
    OUT.mkdir(exist_ok=True)
    path=OUT/"basis.pt"
    if not path.exists():
        tmp=path.with_suffix(".tmp")
        torch.save(D,tmp)
        tmp.replace(path)
    assert torch.equal(D,torch.load(path,map_location="cpu",weights_only=True))
    assert read(TRIAL/"registration.json")["weights"]==digest(SOURCE/"weights.pt")
    assert read(TRIAL/"registration.json")["selection"]==digest(TRIAL/"selection.json")
    assert read(TRIAL/"check.json")["paired"]==512
    net=base.policy(SOURCE/"weights.pt","cpu")
    op=AngleAdam(net,D,PARAMS["slow"])
    gen=torch.Generator().manual_seed(SEED)
    z=torch.randn(31,627,generator=gen)
    v=torch.randn(31,8,generator=gen)
    target=base.policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    with torch.no_grad():h=target.head[0](z)
    probe=torch.zeros(15,requires_grad=True)
    logits=target.head[2]((h+z[:,COLUMNS]@(D@probe).T).relu())
    assert torch.equal(net.head(z),logits)
    exact=torch.autograd.grad((logits*v).sum(),probe)[0]
    op.zero_grad()
    (net.head(z)*v).sum().backward()
    given=op.project_grad().detach().clone()
    assert torch.allclose(exact,given,atol=2.e-5) and given.abs().max()>0
    torch.nn.utils.clip_grad_norm_([op.gain],1.,error_if_nonfinite=True)
    op.step()
    other=base.policy(SOURCE/"weights.pt","cpu")
    second=AngleAdam(other,D,PARAMS["slow"])
    other.load_state_dict(copy.deepcopy(net.state_dict()))
    second.load_state_dict(copy.deepcopy(op.state_dict()))
    for model,opt in ((net,op),(other,second)):
        opt.zero_grad()
        (model.head(z)*v.roll(1,dims=1)).sum().backward()
        opt.project_grad()
        torch.nn.utils.clip_grad_norm_([opt.gain],1.,error_if_nonfinite=True)
        opt.step()
    assert torch.equal(op.gain,second.gain)
    assert all(torch.equal(other.state_dict()[k],val)for k,val in net.state_dict().items())
    with patch.object(window,"COLUMNS",COLUMNS):changes=window.diff(state(SOURCE),net.state_dict())
    assert 0<changes<=128*len(COLUMNS)
    error=float((exact-given).abs().max())
    assert error<1.e-4
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),gradient_max_diff=error,gradient_before_clipping=True,
        synthetic_updates=2,restored=True,columns=24,changed=changes,rank=15))
    print(read(OUT/"check.json"),flush=True)

def point(lesson,arm,temp,b,seed,bank,rows):
    tag=f"angleonline48-{lesson}-{arm}-t{int(temp*100)}"
    initial=measure.initialize
    D=torch.load(OUT/"basis.pt",map_location="cpu",weights_only=True)
    def initialize(name,selected):
        assert name==tag and seed==selected
        learner=initial("grpo",selected)
        learner.net.load_state_dict(torch.load(SOURCE/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        if arm=="plain":
            for g in learner.optim.param_groups:
                assert g["weight_decay"]==0
                g["lr"]=PARAMS[arm]
            window.limit(learner.net)
        else:learner.optim=AngleAdam(learner.net,D,PARAMS[arm])
        return learner
    cfg=dict(method="grpo",group=4,origin=tag,course="angleonline48",seed=seed,budget=b,lesson=lesson,temperature=temp,starts_per_batch=16,
             learning_rate=PARAMS[arm],family_bank=digest(FOLDER/"train.json"),selection=digest(TRIAL/"selection.json"),
             source_weights=digest(SOURCE/"weights.pt"),registration=digest(OUT/"registration.json"))
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",pooled.fit_pooled),patch.object(pooled,"update",pooled.update if arm=="plain" else update):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(b)
        changed=window.diff(state(SOURCE),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    if s["dev"]>=50:night.verify_candidate(cfg,s)
    publish()
    return dict(origin=tag,arm=arm,temp=temp,lesson=lesson,seed=seed,budget=b,changed=changed,**{k:s[k] for k in ("dev","stage","commands","updates","weights")})

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"residual48/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    bank=read(FOLDER/"train.json")
    rows={r["task_id"]:r for r in bank["native"]}
    results=[]
    repeat=[]
    for b in STEPS:
        for t in TEMPS:
            for lesson in LESSONS:
                for a in PARAMS:
                    results.append(point(lesson,a,t,b,SEED,bank,rows))
                    if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>48:
        for b in STEPS:
            for a in dict.fromkeys(("plain",best["arm"])):
                repeat.append(point(best["lesson"],a,best["temp"],b,SEED+1,bank,rows))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
