"""Дополнительный курс E-0103. Старые реестры и история обучения остаются неизменными."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import random
from unittest.mock import patch
import torch

import family_report
import measure
import night
import verify_series
from pooled_groups import WIDTH, fit_pooled
from protocol import DEV, SEED, course, save
from retry_candidates import rides
from service_skills_maps import OUT, ROOT, TYPES, digest, freeze, read
from train_policy_drift import network

BUDGETS = (4096,16384,32768,49152,65536)
PREFIXES = (20,40,80,160,250)
PILOT = ("side39","grpo",4,SEED)
PAIRS = (("recovery39","gspo",32,SEED),("long39","gspo",32,SEED),
         ("route39","grpo",4,SEED),("two39","grpo",4,SEED),
         ("scratch","grpo",4,SEED),("side39","grpo",4,SEED+1))
TARGET = ROOT/"verified-target.json"


class SkillDeck:
    """Обязательные позиции в цикле и два повтора только по учебным отказам."""
    def __init__(self,pools,seed):
        self.by_band={}
        for k in TYPES:
            for band in range(1,5):
                self.by_band[k,band]=[x["task_id"] for x in pools[k] if x["band"]==band]
        self.base=defaultdict(list)
        for x in pools["native"]:
            self.base[x["family"]].append(x["task_id"])
        self.seed=seed
        self.rng={}
        self.decks={}
        self.weak=set()
        self.mode=None
        self.seen=Counter()
        self.slot=0

    def begin_block(self,cfg):
        mode=cfg["arm"],cfg["band"],cfg["prefix"]
        if mode==self.mode: return
        self.arm,self.band,self.size=self.mode=mode
        self.weak.clear()
        self.decks.clear()
        self.seen.clear()
        self.slot=0

    def deal(self,k,items):
        if not self.decks.get(k):
            rng=self.rng.setdefault(k,random.Random(f"{self.seed}/svc1/{k}"))
            self.decks[k]=rng.sample(items,len(items))
        return self.decks[k].pop()

    def ordinary(self,slot):
        family=self.deal(slot,sorted(self.base))
        return self.deal((slot,family),self.base[family]),"native"

    def next(self):
        slot=self.slot%10
        self.slot+=1
        if slot<5 and self.arm!="original":
            k=TYPES[slot]
            band=(1+(self.seen[k]+slot)%4) if self.arm=="balanced" else self.band
            source=self.by_band[k,band][:self.size//5]
            task=self.deal((k,band),source)
            self.seen[k]+=1
            label=f"{k}-b{band}"
        elif slot>=8 and self.weak:
            rng=self.rng.setdefault("retry",random.Random(self.seed+7))
            task=rng.choice(sorted(self.weak))
            label="retry"
        else:
            task,label=self.ordinary("common" if 5<=slot<8 else "rest")
        self.weak.discard(task)
        return task,label


def advance(band,prefix,report):
    stats=report[str(band)]
    passed=sum(s["qualified"] for s in stats.values())>=43 and min(s["qualified"] for s in stats.values())>=8
    if passed and band<4:
        return band+1,PREFIXES[0]
    if passed:
        return band,prefix
    return band,PREFIXES[min(PREFIXES.index(prefix)+1,len(PREFIXES)-1)]


def assess(rows,tapes):
    groups=defaultdict(lambda:defaultdict(Counter))
    for row,t in zip(rows,tapes,strict=True):
        assert t["name"]==row["name"] and t["steps"]==len(t["commands"])
        assert t["shortest"]==row["feasible_length"]
        k=TYPES[row["group"]]
        expected=row["required"]
        ok=bool(t["success"] and t["services"]==expected)
        groups[str(row["band"])][k].update(n=1,success=t["success"],qualified=int(ok),
            visited=int(bool(t["services"])),clean_shortest=int(ok and t["steps"]==t["shortest"]),
            zero_service_needed=int(not expected),unneeded=int(not expected and bool(t["services"])),
            bumps=t["bumps"],steps=t["steps"])
    assert len(groups)==4
    assert all(set(v)==set(TYPES) and all(c["n"]==10 for c in v.values()) for v in groups.values())
    return {k:{name:dict(c) for name,c in v.items()} for k,v in groups.items()}


@torch.inference_mode()
def skill_check(folder,rows):
    path=folder/"skills-200.json"
    weights=folder/"weights.pt"
    if not path.exists():
        net=network(weights)
        tapes=[]
        for i in range(0,len(rows),20):
            tapes.extend(rides(net,rows[i:i+20],0.,SEED))
        course.register(path,dict(weights=digest(weights),bank=digest(OUT/"validation.json"),tapes=tapes))
    result=read(path)
    assert result["weights"]==digest(weights) and result["bank"]==digest(OUT/"validation.json")
    return assess(rows,result["tapes"])


def settings(spec,arm,budget,band,prefix,reg):
    tag,method,g,seed=spec
    assert arm in ("balanced","original","progressive")
    assert (method,g) in (("grpo",4),("gspo",32))
    assert budget in BUDGETS
    if arm!="progressive":
        band,prefix=0,250
    return dict(method=method,group=g,seed=seed,origin=f"sv1-{tag}-{arm}",course="skills-v1",
        arm=arm,budget=budget,band=band,prefix=prefix,learning_rate=.000025,temperature=.25,
        starts_per_batch=WIDTH if g==4 else 1,source_weights=reg["donors"][tag]["sha"],
        study=digest(OUT/"registration.json"))


@contextmanager
def study_root():
    # Keep the new inventory separate from all archived E-0103 manifests.
    with patch.object(night,"HERE",OUT),patch.object(measure,"HERE",OUT),patch.object(family_report,"HERE",OUT):
        yield


def point(cfg,reg,pools,rows,validation,donor):
    source=reg["donors"][donor]["path"]
    original=measure.initialize
    def initialize(name,seed):
        assert name==cfg["origin"] and seed==cfg["seed"]
        learner=original("scratch",seed)
        if source:
            weights=ROOT/source/"weights.pt"
            assert digest(weights)==cfg["source_weights"]
            learner.net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
        assert next(learner.net.parameters()).is_cuda and not learner.optim.state
        for g in learner.optim.param_groups: g["lr"]=cfg["learning_rate"]
        return learner

    trainer=fit_pooled if cfg["group"]==4 else night.fit
    with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",trainer):
        result=night.run(cfg,pools,rows,SkillDeck)
    folder=OUT/"runs"/night.key(cfg)/str(cfg["budget"])
    if source:
        origin=OUT/"baselines"/f"{cfg['origin']}-{cfg['seed']}"
        assert read(origin/"dev/rides.json")==read(ROOT/source/"dev/rides.json")
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":{x["name"] for x in course.bank("stage")}}
    verify_series.evaluate(folder,result,ids)
    family_report.audit(folder)
    if not (folder/"reward-profile.json").exists():
        family_report.reward_profile(folder,result,folder/"reward-profile.json")
    if result["dev"]>=reg["target"]:
        check=night.replay_dev(cfg,result)
        if check["dev"]!=result["dev"] or check["n"]!=100:
            raise ValueError("Independent dev check failed")
        save(TARGET,dict(check,folder=folder.relative_to(ROOT).as_posix()))
        return None
    metrics=skill_check(folder,validation)
    record=dict(folder=folder.relative_to(ROOT).as_posix(),config=cfg,service=metrics,
                **{k:result[k] for k in ("dev","stage","skills","weights","groups","updates","commands")})
    course.register(folder/"service-report.json",record)
    return record


def compare(spec,reg,pools,rows,validation):
    arms=["original","balanced"]
    if spec==PILOT: arms.append("progressive")
    stage,size=1,PREFIXES[0]
    reports=[]
    for budget in BUDGETS:
        for arm in arms:
            if TARGET.exists(): return None
            cfg=settings(spec,arm,budget,stage,size,reg)
            result=point(cfg,reg,pools,rows,validation,spec[0])
            if result is None: return None
            reports.append(result)
            if arm=="progressive":
                stage,size=advance(stage,size,result["service"])
    return reports


def main():
    if TARGET.exists() or (OUT/"complete.json").exists(): return
    reg=read(OUT/"registration.json")
    admission=read(OUT/"admission.json")
    assert admission["registration"]==digest(OUT/"registration.json")
    assert admission["check"]==digest(OUT/"schedule-check.json")
    assert read(OUT/"schedule-check.json")["registration"]==admission["registration"]
    assert reg["budgets"]==list(BUDGETS) and reg["target"]==50 and reg["device"]=="cuda"
    assert all(digest(ROOT/file)==value for file,value in reg["files"].items())
    assert digest(OUT/"objectives.py")==digest(ROOT/"objectives.py")
    assert digest(DEV)==read(OUT/"data-check.json")["dev"]
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    pools=read(OUT/"train-pools.json")
    rows={x["task_id"]:x for group in pools.values() for x in group}
    validation=[x for group in read(OUT/"validation.json").values() for x in group]
    assert len(rows)==1960 and len(validation)==200
    assert {x["geometry"] for x in validation}.isdisjoint(x["geometry"] for x in rows.values())
    records=[]
    with study_root():
        for i,spec in enumerate((PILOT,*PAIRS)):
            reports=compare(spec,reg,pools,rows,validation)
            if reports is None: return
            path=OUT/f"comparison-{i:02d}.json"
            course.register(path,dict(spec=spec,points=reports))
            records.append(dict(path=path.name,sha=digest(path)))
    course.register(OUT/"complete.json",dict(registration=admission["registration"],records=records))


if __name__=="__main__":
    # Stable import name for checkpointing the sampler.
    import sys
    if sys.argv[1:]==["--check"]:
        from service_skills_check import check
        check()
    elif not sys.argv[1:]:
        import service_skills_course
        service_skills_course.main()
    else:
        raise SystemExit("Expected --check or no arguments")
