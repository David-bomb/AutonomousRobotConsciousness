"""Вновь предъявлять карты после первого обновления GRPO, сохраняя физические старты."""
from pathlib import Path
from unittest.mock import patch
import sys
import copy
import torch

from protocol import HERE,course,digest,read,SEED
from service_lesson48 import SOURCE,OUT as PARENT,Lesson,PARAMS
from service_window_training import state,TARGET
import service_window_training as window
from frontier_data import FOLDER
from family_report import publish
from pooled_groups import fit_pooled
import measure
import night

OUT=HERE/"repeatlesson48"
STEPS=(8192,32768)
TEMPS=(.05,.25)
LESSONS=("failure","close")
MODES=("fresh","retry","replay")
WIDTH=16

class Revisit:
    def __init__(self,pools,seed):
        self.base=Lesson(pools,seed)
        self.weak=set()
        self.pending=[]
        self.batch=[]
        self.decisions=[]
        self.position=0
        self.second=False
        self.mode=None
        self.last=None
    def begin_block(self,cfg):
        self.base.begin_block(cfg)
        assert self.mode in (None,cfg["mode"])
        self.mode=cfg["mode"]
    def next(self):
        assert self.last is None
        if not self.pending:
            self.pending=[self.base.next() for _ in range(WIDTH)]
            self.batch=[]
        chosen=self.pending.pop(0)
        self.last=chosen
        return chosen
    def observe_group(self,kind,wins,n):
        assert self.last[1]==kind and 0<=wins<=n==4
        task,_=self.last
        if not kind.startswith("again_"):
            self.batch.append((task,kind,wins))
        self.last=None
        self.position=(self.position+1)%WIDTH
        if not self.position:
            assert not self.pending
            if not self.second and self.mode!="fresh":
                assert len(self.batch)==WIDTH
                repeat=[(t,"again_"+k)for t,k,w in self.batch if self.mode=="replay" or w<n]
                self.pending=repeat+[self.base.next()for _ in range(WIDTH-len(repeat))]
                self.decisions.append(len(repeat))
            self.second=not self.second
            self.batch=[]

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),selection=digest(PARENT/"selection.json"),
        bank=digest(PARENT/"registration.json"),train=digest(FOLDER/"train.json"),code={f:digest(HERE/f) for f in ("service_lesson48.py",
        "service_columns48.py","service_window_training.py","night.py","objectives.py","pooled_groups.py")},
        lessons=LESSONS,modes=MODES,params=PARAMS["service"],temperature=TEMPS,G=4,starts=WIDTH,budgets=STEPS,lr=.000025,epochs=2,
        design="Phase 153 warm start, service weights, same shuffles and alternating fresh winners. First 16 starts paired. For each block of 16 fresh groups compare 16 new groups vs presenting every task of the previous block again vs repeating only groups short of four wins then filling with fresh tasks. Each repeated group contains four new stochastic trips, no tape reuse, never repeat a repeat. Current schedule survives budget boundaries. No new inputs. Repeat best vs paired fresh on seed+1 above 48. Verify cutoff 50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    assert read(PARENT/"registration.json")["weights"]==digest(SOURCE/"weights.pt")
    assert read(PARENT/"registration.json")["selection"]==digest(PARENT/"selection.json")
    checks={}
    for lesson in LESSONS:
        ref=Lesson(None,SEED)
        ref.begin_block(dict(lesson=lesson))
        tape=[ref.next() for i in range(512)]
        for mode in MODES:
            cfg=dict(mode=mode,lesson=lesson)
            stream=Revisit(None,SEED)
            stream.begin_block(cfg)
            trial=[]
            j=0
            for i in range(512):
                if i%29==0:
                    stream=copy.deepcopy(stream)
                    stream.begin_block(cfg)
                task,kind=stream.next()
                if not kind.startswith("again_"):
                    assert tape[j]==(task,kind)
                    j+=1
                trial.append((task,kind))
                stream.observe_group(kind,i%5,4)
            assert trial[:16]==tape[:16]
            assert (trial==tape)==(mode=="fresh")
            if mode!="fresh":
                for m in range(0,512,32):
                    expected=[(t,"again_"+k)for i,(t,k)in enumerate(trial[m:m+16],m) if mode=="replay" or i%5!=4]
                    assert [q for q in trial[m+16:m+32]if q[1].startswith("again_")]==expected
            checks[lesson+"-"+mode]=dict(fresh=j,repeated=512-j)
    for outcome in (0,4):
        stream=Revisit(None,SEED)
        stream.begin_block(dict(lesson="failure",mode="retry"))
        for j in range(128):
            task,kind=stream.next()
            assert kind.startswith("again_")==bool(j//16%2 and not outcome)
            stream.observe_group(kind,outcome,4)
        assert stream.decisions==[16 if not outcome else 0]*4
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),schedules=checks,paired=16))
    print(read(OUT/"check.json"),flush=True)

def point(lesson,mode,temp,b,seed,bank,rows):
    tag=f"repeatlesson48-{lesson}-{mode}-t{int(temp*100)}"
    initial=measure.initialize
    def initialize(name,selected):
        assert name==tag and seed==selected
        learner=initial("grpo",selected)
        learner.net.load_state_dict(torch.load(SOURCE/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups:
            assert g["weight_decay"]==0
            g["lr"]=.000025
        window.limit(learner.net)
        return learner
    cfg=dict(method="grpo",group=4,origin=tag,course="repeatlesson48",mode=mode,seed=seed,budget=b,lesson=lesson,temperature=temp,starts_per_batch=16,
             learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),selection=digest(PARENT/"selection.json"),source_weights=digest(SOURCE/"weights.pt"))
    with patch.object(window,"COLUMNS",PARAMS["service"]),patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
        s=night.run(cfg,bank,rows,Revisit)
        path=HERE/"runs"/night.key(cfg)/str(b)
        changed=window.diff(state(SOURCE),state(path))
    assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    if s["dev"]>=50:night.verify_candidate(cfg,s)
    publish()
    return dict(origin=tag,mode=mode,temp=temp,lesson=lesson,seed=seed,budget=b,changed=changed,**{k:s[k] for k in ("dev","stage","commands","updates","weights")})

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"angleonline48-v2/complete.json").exists() and torch.cuda.is_available()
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
                for a in MODES:
                    results.append(point(lesson,a,t,b,SEED,bank,rows))
                    if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>48:
        for b in STEPS:
            for mode in dict.fromkeys(("fresh",best["mode"])):
                repeat.append(point(best["lesson"],mode,best["temp"],b,SEED+1,bank,rows))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
