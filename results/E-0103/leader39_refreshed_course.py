"""Сравнить старую и актуальную подборку восстанавливаемых карт у одного и того же донора."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import torch
import early_family39 as early
import leader_family as original
import measure
import night
from family_report import publish
from leader39_recoverability import OUT as PROFILE
from protocol import HERE, SEED, course, digest, read

OUT=HERE/"leader39-refreshed-course"
ARMS=("old","fresh")


class MatchedSchedule(original.NativeFamilySchedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        self.seed=seed
        self.native_family={r["task_id"]:r["family"] for r in pools["native"]}
        self.labelsets={"old":self.strata["recoverable"],"fresh":{}}
        for tid,v in read(PROFILE/"result.json")["labels"].items():
            if v["kind"]=="recoverable":
                self.labelsets["fresh"].setdefault(v["family"],[]).append(tid)
        self.reclassified_decks={}
        self.laps={}

    def begin_block(self,cfg):
        super().begin_block(cfg)
        self.version=cfg["calibration_version"]
        assert self.front and self.version in ARMS

    def next(self):
        # Advance the archived sampler in BOTH arms, including the original map draw.
        original_task,kind=super().next()
        if kind!="recoverable":
            return original_task,kind
        fam=self.native_family[original_task]
        if not self.reclassified_decks.get(fam):
            epoch=self.laps.get(fam,0)
            self.laps[fam]=epoch+1
            prefix=f"E103/native-front39/{self.seed}/{fam}/{epoch}/"
            options=self.labelsets[self.version][fam]
            self.reclassified_decks[fam]=sorted(options,key=lambda k:sha256((prefix+k).encode()).digest())
        return self.reclassified_decks[fam].pop(),kind


def register():
    d=read(PROFILE/"result.json")
    assert d["eligible"]
    spec=dict(code=digest(Path(__file__)),population=digest(PROFILE/"result.json"),
              old=digest(original.OUT/"calibration-result.json"),families=d["family_macro"],source=digest(early.LEADER/"weights.pt"),
              early=digest(early.OUT/"registration.json"),methods=digest(HERE/"objectives.py"),seed=SEED,device="cuda",
              budgets=early.EARLY,design=
              "Freeze the same online39 start, default unmodified paper losses and budgets as early-family39. At G16 "
              "and G32 take GRPO and that group's strongest prior non-GRPO. Compare historical28 versus refreshed39 "
              "recoverability labels. Both compared arms consume the exact original native scheduler stream for ALL "
              "slots; on the four recovery slots use the original drawn family and a separate per-family shuffled deck "
              "over eligible TRAIN parents. Old/fresh decks use a common deterministic hash priority keyed by task, "
              "family and epoch, preserving relative order on shared tasks. Original archived early39 is a second "
              "control for any impact of deck order alone. All other slot draws match given identical failure feedback. "
              "Keep normal own failed-task retry. Use natural 1024/4096/16384 budget cuts. If a refreshed arm exceeds "
              "39 and BOTH paired controls at the same budget, extend that method and matched old to 65536, then repeat "
              "fresh versus matched old on second seed up to the best first-seed budget. Stop on independently verified "
              "dev50. Report calibrating episodes separately from optimizer interactions.")
    course.register(OUT/"registration.json",spec)
    return spec


def pools():
    p=read(HERE/"train-pools.json")
    p.update(read(original.FOLDER/"train.json"))
    p.update({"goal-"+k:v for k,v in read(original.MAPS/"train.json").items()})
    return p


def check():
    spec=register()
    p=pools()
    a,b=MatchedSchedule(p,SEED),MatchedSchedule(p,SEED)
    ref=original.NativeFamilySchedule(p,SEED)
    ref.begin_block({"course":original.FRONT})
    for arm,s in zip(ARMS,(a,b),strict=True):
        s.begin_block(dict(course=original.FRONT,calibration_version=arm))
    changed=targets=0
    for i in range(1000):
        # Identical prescribed feedback only for verifying untouched slots and RNG consumption.
        if i%10==9:
            for s in (a,b,ref): s.weak.add(p["native"][i%len(p["native"])]["task_id"])
        x,y,z=a.next(),b.next(),ref.next()
        assert x[1]==y[1]==z[1]
        if z[1]=="recoverable":
            targets+=1
            f=a.native_family[z[0]]
            assert a.native_family[x[0]]==b.native_family[y[0]]==f
            assert x[0] in a.labelsets["old"][f] and y[0] in b.labelsets["fresh"][f]
            changed+=x[0]!=y[0]
        else:
            assert x==y==z
    assert targets==400 and changed>0
    course.register(OUT/"check.json",dict(code=spec["code"],draws=1000,matched_background=600,
        identical_target_families=targets,changed_target_ids=changed,actual_training_retries_policy_specific=True))
    print("Matched refreshed native curriculum",changed,targets,flush=True)


def main():
    spec=register()
    assert read(OUT/"check.json")["code"]==spec["code"] and torch.cuda.is_available()
    control=read(early.OUT/"complete.json")
    archives={(r["method"],r["group"],r["budget"]):r for r in control["outcomes"]
              if r["origin"]=="early-online39" and r["seed"]==SEED}
    p=pools()
    rows={r["task_id"]:r for tasks in p.values() for r in tasks}
    points={}
    original_init=measure.initialize
    def point(m,g,arm,b,seed=SEED):
        k=m,g,arm,b,seed
        if k in points: return False
        name="recovery39-"+arm
        cfg=dict(method=m,group=g,origin=name,course=original.FRONT,seed=seed,budget=b,learning_rate=.000025,
                 family_bank=digest(original.FOLDER/"train.json"),achieved_bank=digest(original.MAPS/"train.json"),
                 frontier=spec["old"] if arm=="old" else spec["population"],calibration_version=arm,source_weights=spec["source"])
        def initialize(n,s):
            assert n==name
            learner=original_init("grpo",s)
            learner.net.load_state_dict(torch.load(early.LEADER/"weights.pt",map_location="cuda",weights_only=True)["state"])
            for opt in learner.optim.param_groups: opt["lr"]=cfg["learning_rate"]
            return learner
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize):
            r=night.run(cfg,p,rows,MatchedSchedule)
        assert r["config"]==cfg and read(HERE/"baselines"/f"{name}-{seed}"/"dev/rides.json")==read(early.LEADER/"dev/rides.json")
        points[k]=dict(method=m,group=g,arm=arm,budget=b,seed=seed,folder="runs/"+night.key(cfg)+"/"+str(b),
                       **{q:r[q] for q in ("dev","stage","bumps","weights","groups","commands","updates")})
        if r["dev"]>=50: night.verify_candidate(cfg,r)
        publish()
        return (HERE/"verified-target.json").exists()
    for b in early.EARLY:
        for g in (16,32):
            for m in ("grpo",control["selected"][str(g)]):
                for arm in ARMS:
                    if point(m,g,arm,b): return
    for g in (16,32):
        for m in ("grpo",control["selected"][str(g)]):
            good=[points[m,g,"fresh",b,SEED] for b in early.EARLY if
                  points[m,g,"fresh",b,SEED]["dev"]>max(39,points[m,g,"old",b,SEED]["dev"],archives[m,g,b]["dev"])]
            if not good: continue
            for arm in ARMS:
                if point(m,g,arm,65536): return
            good.append(points[m,g,"fresh",65536,SEED])
            best=max(good,key=lambda r:(r["dev"],r["stage"],-r["bumps"],-r["budget"]))
            for b in (*early.EARLY,65536):
                for arm in ARMS:
                    if point(m,g,arm,b,SEED+1): return
                if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),early=digest(early.OUT/"complete.json"),
                    outcomes=list(points.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
