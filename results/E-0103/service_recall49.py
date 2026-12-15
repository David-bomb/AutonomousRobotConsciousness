"""Повторно обучить три сети с 49 финишами на своих потерянных и сохранённых задачах."""
from pathlib import Path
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

from service_post49 import source,PARENTS
from service_sequence49 import OUT as TRIAL
from service_recover49 import OUT as NEW,PARENTS as ADD
import service_wakeonline48 as core
from service_wakeonline48 import update,ThresholdAdam,make_basis,verify_gradient

OUT=HERE/"recall49"
WEIGHTS={**PARENTS,**ADD}
STEPS=(2048,8192)
T=.25
PARAMS={"plain":.000025,"separate":.003}
LESSONS=("random","recover","trade")
COLUMNS=list(range(615,623))
SEEDS=(SEED,SEED+1)

def roles():
    rows,_,prev,_=rows_of(0)
    result={}
    for k,path in WEIGHTS.items():
        if k in PARENTS:
            _,tapes=source(k)
        else:
            rec=read(NEW/"result.json")
            reg=read(NEW/"registration.json")
            assert reg["train"]==digest(FOLDER/"train.json") and reg["weights"][k]==digest(path/"weights.pt")
            assert digest(NEW/"registration.json")==rec["registration"]
            assert digest(NEW/k/"result.json")==rec["results"][k]["receipt"]
            files=read(NEW/k/"result.json")["files"]
            tapes=[]
            for n in range(0,960,20):
                f=NEW/k/f"{n:04d}.json"
                assert digest(f)==files[f.name]
                tapes.extend(read(f))
        data={j:[] for j in ("old","both","new","neither")}
        for row,t,u in zip(rows,prev,tapes,strict=True):
            assert row["name"]==t["name"]==u["name"]and "train" in row["name"]
            tag=("both" if u["success"] else "old") if t["success"] else ("new" if u["success"] else "neither")
            data[tag].append(row["task_id"])
        assert len(set(sum(data.values(),[])))==960 and len(data["both"])+len(data["old"])==373
        assert data["old"]and data["new"]
        data["random"]=random.Random(SEED).sample(data["neither"],len(data["old"]))
        result[k]=data
    return result

class Lesson:
    def __init__(self,pools,seed):
        self.selection=read(OUT/"selection.json")
        self.data=None
        self.rng={k:random.Random(f"E103-wakeonline48/{seed}/"+("loss" if k in ("old","random")else "win")) for k in self.selection['minus100']}
        self.order={k:[] for k in self.rng}
        self.i=0
        self.weak=set()
        self.lesson=None
    def begin_block(self,cfg):
        assert self.lesson in (None,cfg["lesson"])
        self.lesson=cfg["lesson"]
        self.data=self.selection[cfg["parent"]]
    def next(self):
        lost,won={"random":("random","both"),"recover":("old","both"),"trade":("old","new")}[self.lesson]
        k=won if self.i%2 else lost
        self.i+=1
        if not self.order[k]:self.order[k]=self.rng[k].sample(self.data[k],len(self.data[k]))
        return self.order[k].pop(),k

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,seeds=SEEDS,weights={k:digest(f/"weights.pt")for k,f in WEIGHTS.items()},
        selection=digest(OUT/"selection.json"),banks=[digest(d/"result.json")for d in (TRIAL,NEW)],train=digest(FOLDER/"train.json"),
        basis=digest(OUT/"basis.pt"),source=digest(WAKE/"screening.json"),reference=digest(ORIGINAL/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_sequence49.py","service_post49.py","service_recover49.py","service_wakeonline48.py",
            "service_post48.py","service_wake48.py","service_lesson48.py","service_window_training.py","night.py","objectives.py","pooled_groups.py")},
        lessons=LESSONS,params=PARAMS,temperature=T,G=4,starts=16,budgets=STEPS,columns=COLUMNS,control=COLS["service"],epochs=2,
        design="Start with the three CPU-verified 49 online snapshots (170 early results and 173 at 8192). Recompute previously lost and gained sets separately for each network vs the same policy of 144. As in 173, interleave lost with maintained, lost with gained or the same count of random repeated shared failures with maintained. Compare GRPO G4 adjusting the 56 previous-command weights independently versus the 20 service input columns. Two complete seeds, same draws across optimizers, full starts. Stop only at verified 50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    data=roles()
    course.register(OUT/"selection.json",data)
    for k,actor in WEIGHTS.items():
        proof=read(actor/"dev-native-cpu-replay.json")
        assert proof["dev"]==49 and proof["weights"]==digest(actor/"weights.pt")and proof["all_records_equal"]
        for seed in SEEDS:
            schedules={}
            for lesson in LESSONS:
                schedule=Lesson(None,seed)
                schedule.begin_block(dict(parent=k,lesson=lesson))
                tape=[schedule.next()for _ in range(1024)]
                schedules[lesson]=tape
                for seq in (tape[::2],tape[1::2]):
                    assert len({name for t,name in seq})==1
                    assert {t for t,name in seq}==set(data[k][seq[0][1]])
            assert schedules["random"][1::2]==schedules["recover"][1::2]
            assert schedules["recover"][::2]==schedules["trade"][::2]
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
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=tests,gradient_before_clipping=True,
        sizes={k:{g:len(v)for g,v in d.items()}for k,d in data.items()},paired=512,synthetic_updates=2,restored=True))
    print(read(OUT/"check.json"),flush=True)

def point(key,lesson,arm,b,seed,bank,rows):
    SOURCE=WEIGHTS[key]
    tag=f"recall49-{key}-{lesson}-{arm}"
    temp=T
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
    cfg=dict(method="grpo",group=4,origin=tag,course=OUT.name,parent=key,seed=seed,budget=b,lesson=lesson,temperature=temp,starts_per_batch=16,
             learning_rate=PARAMS[arm],family_bank=digest(FOLDER/"train.json"),selection=digest(OUT/"selection.json"),
             source_weights=digest(SOURCE/"weights.pt"),registration=digest(OUT/"registration.json"))
    with patch.object(window,"COLUMNS",COLS["service"] if arm=="plain" else COLUMNS),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",pooled.fit_pooled),patch.object(pooled,"update",pooled.update if arm=="plain" else update),patch.object(core,"OUT",OUT):
        s=night.run(cfg,bank,rows,Lesson)
        path=HERE/"runs"/night.key(cfg)/str(b)
        changed=window.diff(state(SOURCE),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    if s["dev"]>=50:night.verify_candidate(cfg,s)
    publish()
    return dict(origin=tag,parent=key,arm=arm,temp=temp,lesson=lesson,seed=seed,budget=b,changed=changed,**{k:s[k] for k in ("dev","stage","commands","updates","weights")})

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"requiredlesson49/complete.json").exists()and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    bank=read(FOLDER/"train.json")
    rows={r["task_id"]:r for r in bank["native"]}
    results=[]
    repeat=[]
    for seed,record in zip(SEEDS,(results,repeat),strict=True):
        for b in STEPS:
            for k in WEIGHTS:
                for lesson in LESSONS:
                    for arm in PARAMS:
                        record.append(point(k,lesson,arm,b,seed,bank,rows))
                        if TARGET.exists():return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
