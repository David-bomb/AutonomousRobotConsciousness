"""Сопоставить 4, 16, 32 поездки с одного старта при обучении 56 параметров GRPO."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import random
from service_wake48 import OUT as WAKE,SOURCE as ORIGINAL
import service_window_training as window
from service_window_training import state,TARGET
from frontier_data import FOLDER
from family_report import publish
import pooled_groups as pooled
import measure
import night

from service_post49 import PARENTS
from service_recover49 import PARENTS as ADD
import service_wakeonline48 as core
from service_wakeonline48 import ThresholdAdam,make_basis,verify_gradient

import json
from types import SimpleNamespace
import service_countpool49 as batch
from service_recall49 import OUT as RECALL

OUT=HERE/"grouprecall49"
WEIGHTS={"original":core.SOURCE,**PARENTS,**ADD}
GROUPS=(4,16,32)
STEPS=(16,32)
T=.25
COLUMNS=list(range(615,623))
SEEDS=(SEED,SEED+1)

def selection():
    sources={"original":core.OUT,**{k:RECALL for k in WEIGHTS if k!="original"}}
    bykey={}
    for key,folder in sources.items():
        rec=read(folder/"registration.json")
        assert rec["selection"]==digest(folder/"selection.json")
        assert rec["train"]==digest(FOLDER/"train.json")
        h=rec["weights"]
        assert (h if key=="original"else h[key])==digest(WEIGHTS[key]/"weights.pt")
        values=read(folder/"selection.json")
        bykey[key]=values if key=="original" else values[key]
    return bykey

class Lesson:
    def __init__(self,pools,seed):
        self.items=read(OUT/"orders.json")[str(seed)]
        self.order=None
        self.i=0
        self.weak=set()
    def begin_block(self,cfg):
        p=self.items[cfg["parent"]]
        assert self.order is None or self.order==p
        self.order=p
    def next(self):
        item=self.order[self.i]
        self.i+=1
        return item

def plan(seed,records):
    bank={item["task_id"]for item in read(FOLDER/"train.json")["native"]}
    orders={}
    for key,vals in records.items():
        rng={k:random.Random(f"E103-wakeonline48/{seed}/"+("loss" if k=="old"else "win"))for k in ("old","both")}
        order={k:[]for k in rng}
        result=[]
        for i in range(max(STEPS)):
            k="old" if i%2==0 else "both"
            if not order[k]:order[k]=rng[k].sample(vals[k],len(vals[k]))
            task=order[k].pop()
            assert task in bank
            result.append([task,k])
        orders[key]=result
    ref=core.Lesson(None,seed)
    ref.begin_block(dict(lesson="recover"))
    assert [list(ref.next())for _ in range(max(STEPS))]==orders["original"]
    return orders

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,seeds=SEEDS,weights={k:digest(f/"weights.pt")for k,f in WEIGHTS.items()},
        selection=digest(OUT/"selection.json"),orders=digest(OUT/"orders.json"),train=digest(FOLDER/"train.json"),
        basis=digest(OUT/"basis.pt"),control=digest(core.OUT/"registration.json"),paired=digest(RECALL/"registration.json"),
        code={f:digest(HERE/f)for f in ("service_countpool49.py","service_recall49.py","service_wakeonline48.py",
            "service_wake48.py","service_window_training.py","night.py","objectives.py","pooled_groups.py","family_report.py")},
        method="grpo",temperature=T,groups=GROUPS,starts=16,planned_groups=STEPS,lr=.003,columns=COLUMNS,epochs=2,
        design="Repeatable isolated G comparison after 16 and 32 train starts on four starting networks. Same recovery orders as phases 173 and 195. Every 16 starts are collected with a fixed agent. Advantages normalized separately per task. Two epochs with one Adam update per group per epoch regardless of G. Equal weight per trajectory. Optimize only 56 previous-command weights. Budgets in full physical commands are outcomes. Two seeds. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)

def objective_check(width):
    # No training. Synthetic unequal lengths and both clipped and interior likelihood ratios.
    n=3
    lens=[1+(j*7)%11 for j in range(width*n)]
    paths=[]
    i=0
    for length in lens:
        paths.append(list(range(i,i+length)))
        i+=length
    adv=[(-1.,0.,.25,.75)[k%4] for k in range(len(paths))]
    values=torch.linspace(-.4,.4,i,dtype=torch.float64)
    old=-torch.ones(i,dtype=torch.float64)
    def run(ref):
        net=torch.nn.Linear(i,1,bias=False,dtype=torch.float64)
        with torch.no_grad():net.weight[0].copy_(old+values)
        out=[]
        learner=SimpleNamespace(net=net,optim=torch.optim.SGD(net.parameters(),lr=0.),cfg={"batch":9},rng=random.Random(SEED))
        def evaluate(z,part):return z.net.weight[0,part],old[part]
        def record(z):
            out.append(z.net.weight.grad[0].clone())
            return float(out[-1].norm())
        if ref:
            with patch.object(pooled,"logps",evaluate),patch.object(pooled,"update",record):
                stats=pooled.fit_pooled(learner,paths,adv,"grpo")
        else:
            with patch.object(batch,"logps",evaluate),patch.object(batch,"apply_update",record):
                stats=batch.fit_groups(learner,paths,adv,"grpo",width)
        assert len(stats)==len(out)==n*2
        return torch.stack(out),torch.tensor(stats,dtype=torch.float64)
    gradients,stats=run(False)
    if width==4:
        g0,s0=run(True)
        assert torch.equal(g0,gradients)and torch.equal(s0,stats)
    x=values.clone().requires_grad_()
    ratios=x.exp()
    score=0.
    for j,path in enumerate(paths):
        v=ratios[path]
        score=score-torch.minimum(v*adv[j],v.clamp(.8,1.2)*adv[j]).mean()/len(paths)
    exact=torch.autograd.grad(score,x)[0]
    diff=(gradients.mean(0)-exact).abs().max()
    assert diff<1.e-10 and abs(stats[:,0].mean().item()-score.item())<1.e-10
    return dict(max_error=float(diff),tokens=i,seed=SEED,steps=n*2)

def check():
    torch.set_num_threads(1)
    records=selection()
    orders={str(seed):plan(seed,records)for seed in SEEDS}
    course.register(OUT/"orders.json",orders)
    course.register(OUT/"selection.json",records)
    for k,path in WEIGHTS.items():
        p=read(path/"dev-native-cpu-replay.json")
        assert p["weights"]==digest(path/"weights.pt") and p["dev"]==(48 if k=="original"else 49)
        for seed in SEEDS:
            s=Lesson(None,seed)
            for cap in STEPS:
                s.begin_block(dict(parent=k))
                while s.i<cap:
                    assert orders[str(seed)][k][s.i]==s.next()
    basis=make_basis()
    path=OUT/"basis.pt"
    if not path.exists():
        tmp=path.with_suffix(".tmp")
        torch.save(basis,tmp)
        tmp.replace(path)
    saved=torch.load(path,map_location="cpu",weights_only=True)
    assert all(torch.equal(D,saved[k])for k,D in basis.items())
    tests={}
    for k,p in WEIGHTS.items():
        with patch.object(core,"OUT",OUT),patch.object(core,"SOURCE",p):
            tests[k]=verify_gradient(basis["separate"])
    losses={str(g):objective_check(g) for g in GROUPS}
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),projection=tests,objective=losses,
        equal_reference_G4=True,starts=STEPS,updates=[2*n for n in STEPS]))
    print(losses,flush=True)

def point(key,width,cap,seed,bank,rows):
    source=WEIGHTS[key]
    tag=f"grouprecall49-{key}"
    initial=measure.initialize
    D=torch.load(OUT/"basis.pt",map_location="cpu",weights_only=True)["separate"]
    def initialize(name,selected):
        assert name==tag and seed==selected
        learner=initial("grpo",selected)
        learner.net.load_state_dict(torch.load(source/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        learner.optim=ThresholdAdam(learner.net,D,.003)
        return learner
    cfg=dict(method="grpo",group=width,origin=tag,course=OUT.name,parent=key,seed=seed,planned_groups=cap,lesson="recover",temperature=T,
             starts_per_batch=16,learning_rate=.003,family_bank=digest(FOLDER/"train.json"),selection=digest(OUT/"selection.json"),
             source_weights=digest(source/"weights.pt"),group_plan=digest(OUT/"registration.json"))
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"run_locked",batch.run_locked),patch.object(core,"OUT",OUT):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(s["commands"])
        old=state(source)
        new=state(path)
        changed=window.diff(old,new)
        d=new["head.0.weight"][:,COLUMNS]!=old["head.0.weight"][:,COLUMNS]
        assert changed<=56 and not (d&~D.any(-1)).any()
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(source/"dev/rides.json")
    assert s["groups"]==cap and s["updates"]==2*cap and s["config"]==dict(cfg,budget=s["commands"])
    tape=[json.loads(line)for line in (path.parent/"groups.jsonl").read_bytes().splitlines()[:cap]]
    assert [[p["task"],p["kind"]]for p in tape]==read(OUT/"orders.json")[str(seed)][key][:cap]
    assert all(len(p["rides"])==width and p["updates"]==((i+1)//16)*32 for i,p in enumerate(tape))
    if s["dev"]>=50:night.verify_candidate(s["config"],s)
    publish()
    return dict(origin=tag,parent=key,group=width,seed=seed,budget=s["commands"],planned_groups=cap,changed=changed,
                **{k:s[k] for k in ("dev","stage","commands","updates","weights")})

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"first50/complete.json").exists()and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    bank=read(FOLDER/"train.json")
    rows={r["task_id"]:r for r in bank["native"]}
    results=[]
    repeat=[]
    for seed,record in zip(SEEDS,(results,repeat),strict=True):
        for cap in STEPS:
            for key in WEIGHTS:
                for width in GROUPS:
                    record.append(point(key,width,cap,seed,bank,rows))
                    if TARGET.exists():return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
