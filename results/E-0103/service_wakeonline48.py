"""GRPO на поездках после включения семи нейронов. Переучивание на потерянных примерах."""
from pathlib import Path
import copy
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import random
from service_wake48 import OUT as WAKE,SOURCE as ORIGINAL
from service_post48 import rows_of
from service_lesson48 import PARAMS as COLS
import service_radial47 as base
import service_window_training as window
from service_window_training import state,TARGET
from frontier_data import FOLDER
from family_report import publish
import pooled_groups as pooled
import measure
import night

OUT=HERE/"wakeonline48"
SOURCE=WAKE/"all7"/"0"
TRIAL=HERE/"sequence48"/"wake48"
STEPS=(2048,8192)
TEMPS=(.10,.25)
PARAMS={"plain":.000025,"slow":.0003,"fast":.003,"separate":.003}
LESSONS=("random","recover","trade")
COLUMNS=list(range(615,623))

def roles():
    original,_,tapes,_=rows_of(0)
    rec=read(TRIAL/"result.json")
    reg=read(TRIAL/"registration.json")
    assert digest(TRIAL/"registration.json")==rec["registration"]
    assert reg["train"]==digest(FOLDER/"train.json") and reg["weights"]["all7"]==digest(SOURCE/"weights.pt")
    assert reg["actor"]==digest(ORIGINAL/"weights.pt")
    file=TRIAL/"all7"/"result.json"
    assert digest(file)==rec["results"]["all7"]["receipt"]
    new=[]
    for name,h in sorted(read(file)["files"].items()):
        path=file.parent/name
        assert digest(path)==h
        new.extend(read(path))
    data={k:[]for k in ("old","both","new","neither")}
    for row,t,u in zip(original,tapes,new,strict=True):
        assert row["name"]==t["name"]==u["name"] and "train" in row["name"]
        key=("both" if u["success"] else "old") if t["success"] else ("new" if u["success"] else "neither")
        data[key].append(row["task_id"])
    assert [len(v)for v in data.values()]==[11,362,25,562]
    assert len(set(sum(data.values(),[])))==960
    data["random"]=random.Random(SEED).sample(data["neither"],11)
    return data

class Lesson:
    def __init__(self,pools,seed):
        self.data=read(OUT/"selection.json")
        self.rng={k:random.Random(f"E103-wakeonline48/{seed}/"+("loss" if k in ("old","random")else "win")) for k in self.data}
        self.order={k:[] for k in self.data}
        self.i=0
        self.weak=set()
        self.lesson=None
    def begin_block(self,cfg):
        assert self.lesson in (None,cfg["lesson"])
        self.lesson=cfg["lesson"]
    def next(self):
        lost,won={"random":("random","both"),"recover":("old","both"),"trade":("old","new")}[self.lesson]
        k=won if self.i%2 else lost
        self.i+=1
        if not self.order[k]:self.order[k]=self.rng[k].sample(self.data[k],len(self.data[k]))
        return self.order[k].pop(),k

def make_basis():
    units=[a["unit"] for a in read(WAKE/"screening.json")["picks"]["all7"]]
    assert len(units)==len(set(units))==7
    tied=torch.zeros(128,8,7)
    free=torch.zeros(128,8,56)
    for j,u in enumerate(units):
        tied[u,:,j]=1
        free[u,:,j*8:(j+1)*8]=torch.eye(8)
    return {"tied":tied,"separate":free}

class ThresholdAdam:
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
        s["thresholds"]=self.gain.detach().clone()
        s["basis"]=digest(OUT/"basis.pt")
        return s

    @torch.no_grad()
    def load_state_dict(self,values):
        s=dict(values)
        assert s.pop("basis")==digest(OUT/"basis.pt")
        self.gain.copy_(s.pop("thresholds"))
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
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),selection=digest(OUT/"selection.json"),
        bank=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),basis=digest(OUT/"basis.pt"),source=digest(WAKE/"screening.json"),
        code={f:digest(HERE/f) for f in ("service_sequence48.py","service_post48.py","service_wake48.py","service_angleonline48_v2.py",
             "service_lesson48.py","service_window_training.py","night.py","objectives.py","pooled_groups.py")},
        lessons=LESSONS,params=PARAMS,temperature=TEMPS,G=4,starts=16,budgets=STEPS,columns=COLUMNS,control=COLS["service"],epochs=2,
        design="Start with the exact seven-unit preparation of 163. Full native rollouts, collected from the real start. Alternate 11 random shared losses vs 11 newly lost maps with the same stable winners, or those 11 versus 25 new successes. Paired starts per lesson. Compare control updating 20 service columns vs tied shifts for seven units at two rates vs all 56 previous-move coefficients independently. Use the same exploration probabilities and GRPO objective as the other pooled starts. Restart moments per branch. No commands from other policies at training time. Repeat best vs control if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    data=roles()
    course.register(OUT/"selection.json",data)
    schedules={}
    for lesson in LESSONS:
        schedule=Lesson(None,SEED)
        schedule.begin_block(dict(lesson=lesson))
        tape=[schedule.next()for _ in range(1024)]
        schedules[lesson]=tape
        for seq in (tape[::2],tape[1::2]):
            assert len({k for t,k in seq})==1
            assert {t for t,k in seq}==set(data[seq[0][1]])
    assert schedules["random"][1::2]==schedules["recover"][1::2]
    assert schedules["recover"][::2]==schedules["trade"][::2]
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    basis=make_basis()
    path=OUT/"basis.pt"
    if not path.exists():
        tmp=path.with_suffix(".tmp")
        torch.save(basis,tmp)
        tmp.replace(path)
    saved=torch.load(path,map_location="cpu",weights_only=True)
    assert all(torch.equal(D,saved[k]) for k,D in basis.items())
    tests={k:verify_gradient(D)for k,D in basis.items()}
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=tests,gradient_before_clipping=True,
        sizes={k:len(v)for k,v in data.items()},paired=512,synthetic_updates=2,restored=True))
    print(read(OUT/"check.json"),flush=True)

def verify_gradient(D):
    assert torch.linalg.matrix_rank(D.flatten(0,1))==D.shape[-1]
    net=base.policy(SOURCE/"weights.pt","cpu")
    op=ThresholdAdam(net,D,PARAMS["slow"])
    gen=torch.Generator().manual_seed(SEED)
    z=torch.randn(31,627,generator=gen)
    v=torch.randn(31,8,generator=gen)
    target=base.policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    with torch.no_grad():h=target.head[0](z)
    probe=torch.zeros(D.shape[-1],requires_grad=True)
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
    second=ThresholdAdam(other,D,PARAMS["slow"])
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
    return dict(gradient_max_diff=error,changed=changes,rank=D.shape[-1])

def point(lesson,arm,temp,b,seed,bank,rows):
    tag=f"wakeonline48-{lesson}-{arm}-t{int(temp*100)}"
    initial=measure.initialize
    D=torch.load(OUT/"basis.pt",map_location="cpu",weights_only=True)["separate" if arm=="separate"else "tied"]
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
        else:learner.optim=ThresholdAdam(learner.net,D,PARAMS[arm])
        return learner
    cfg=dict(method="grpo",group=4,origin=tag,course="wakeonline48",seed=seed,budget=b,lesson=lesson,temperature=temp,starts_per_batch=16,
             learning_rate=PARAMS[arm],family_bank=digest(FOLDER/"train.json"),selection=digest(OUT/"selection.json"),
             source_weights=digest(SOURCE/"weights.pt"),registration=digest(OUT/"registration.json"))
    with patch.object(window,"COLUMNS",COLS["service"] if arm=="plain" else COLUMNS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",pooled.fit_pooled),patch.object(pooled,"update",pooled.update if arm=="plain" else update):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(b)
        changed=window.diff(state(SOURCE),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    if s["dev"]>=50:night.verify_candidate(cfg,s)
    publish()
    return dict(origin=tag,arm=arm,temp=temp,lesson=lesson,seed=seed,budget=b,changed=changed,**{k:s[k] for k in ("dev","stage","commands","updates","weights")})

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"rotjoint48/complete.json").exists() and torch.cuda.is_available()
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
