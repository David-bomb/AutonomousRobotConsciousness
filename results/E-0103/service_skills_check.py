"""Сборка и проверка расширенного учебного банка. Ни обучения, ни оценочных заездов сети."""
from collections import Counter
import pickle
from unittest.mock import patch

from service_skills_maps import OUT,ROOT,TYPES,digest,freeze,identity,read,shape
import service_skills_course as s
from review_revision import archived_files


def prepare():
    proof=read(OUT/"checks.json")
    assert proof["generator"]==digest(ROOT/"service_skills_maps.py")
    assert proof["verifier"]==digest(ROOT/"service_skills_verify.py")
    assert all(digest(OUT/name)==value for name,value in proof["files"].items())
    assert proof["unique_geometries"]==proof["optimal_lengths_verified"]==1200
    original=ROOT/"family-frontier/train.json"
    assert digest(original)==read(OUT/"generation.json")["source"]["E-0103/family-frontier/train.json"]
    native=read(original)["native"]
    pool={"native":native,**read(OUT/"train.json")}
    train=[x for vs in pool.values() for x in vs]
    valid=[x for vs in read(OUT/"validation.json").values() for x in vs]
    held=read(ROOT/"family-frontier/probe.json")["native"]
    assert len(held)==40 and len(train)==1960 and len(valid)==200
    assert all("train" in x["name"] and "witness" not in x and "commands" not in x for x in train)
    all_rows=train+valid+held
    assert all(x["geometry"]==shape(x["grid"]) and x["task_id"]==identity(x) for x in all_rows)
    for k in ("geometry","name","task_id"):
        assert len({x[k] for x in all_rows})==2200
    freeze(OUT/"train-pools.json",pool)
    assert digest(s.DEV)==read(ROOT/"data-check.json")["dev"]
    freeze(OUT/"data-check.json",dict(train=digest(OUT/"train-pools.json"),original=digest(original),
        supplement=digest(OUT/"train.json"),validation=digest(OUT/"validation.json"),dev=digest(s.DEV),
        full=1960,native=960,added=1000,held=40,skill_validation=200,unique_training_geometries=1960))
    # The native trainer hashes the objective implementation relative to its study.
    snapshot=OUT/"objectives.py"
    if not snapshot.exists():
        with snapshot.open("xb") as f: f.write((ROOT/"objectives.py").read_bytes())
    assert digest(snapshot)==digest(ROOT/"objectives.py")
    return pool,valid


def configuration():
    paths=read(ROOT/"service-stage/design.json")["donors"]
    prior=read(ROOT/"service-stage/registration.json")["donors"]
    donors={"scratch":{"path":None,"sha":"scratch"}}
    for donor,method,g,seed in (s.PILOT,*s.PAIRS):
        if donor=="scratch": continue
        d=ROOT/paths[donor]
        assert digest(d/"weights.pt")==prior[donor]==read(d/"summary.json")["weights"]
        donors[donor]=dict(path=paths[donor],sha=prior[donor])
    files=[ROOT/f for f in ("service_skills_maps.py","service_skills_verify.py","service_skills_course.py",
            "service_skills_check.py","night.py","objectives.py","measure.py","pooled_groups.py","family_report.py",
            "retry_candidates.py","train_policy_drift.py","verify_series.py","service-stage/design.json")]
    files += [OUT/f for f in ("checks.json","train-pools.json","validation.json","data-check.json","objectives.py")]
    return dict(files={p.relative_to(ROOT).as_posix():digest(p) for p in files},donors=donors,
        device="cuda",target=50,budgets=list(s.BUDGETS),sizes=list(s.PREFIXES),pilot=list(s.PILOT),
        pairs=[list(x) for x in s.PAIRS],lr=.000025,temperature=.25,reward="log-linear-exp",
        comparison="Original 960 and balanced 1960. Three common native starts, five additional native or one per service skill, two within-training retries or native. Pilot also adds nested progression by band. Fresh Adam, G4 x16 or G32 x1. Cumulative commands at complete group boundaries.",
        validation="200 separate skill checks. Advance with at least 43/50 and 8/10 per type. Separate unchanged E-0095 and dev E-0018. Stop at first independently reproduced 50/100 dev.")


def trial(pool,reg):
    all_ids={x["task_id"]:x for vs in pool.values() for x in vs}
    counts=Counter()
    for spec in (s.PILOT,*s.PAIRS):
        for arm in ("balanced","original"):
            deck=s.SkillDeck(pool,spec[-1])
            cfg=s.settings(spec,arm,4096,1,20,reg)
            deck.begin_block(cfg)
            chosen=set()
            for i in range(2400):
                if i==911:
                    restored=pickle.loads(pickle.dumps(deck))
                    restored.begin_block(cfg)
                task,k=deck.next()
                if i>=911:
                    assert restored.next()==(task,k)
                assert task in all_ids
                x=all_ids[task]
                chosen.add(task)
                assert "train" in x["name"]
                if arm=="original": assert not x["name"].startswith("svc1-")
                if arm=="balanced" and i%10<5:
                    assert x["family"]=="svc1-"+TYPES[i%10]
                if i%10==0:
                    deck.weak.add(task)
                    if i>=911: restored.weak.add(task)
                counts[arm]+=1
                if k=="retry": counts["repeats"]+=1
            if arm=="balanced":
                assert {x["task_id"] for k in TYPES for x in pool[k]}<=chosen
    for level in range(1,5):
        deck=s.SkillDeck(pool,s.SEED)
        previous=set()
        for size in s.PREFIXES:
            cfg=s.settings(s.PILOT,"progressive",4096,level,size,reg)
            deck.begin_block(cfg)
            seen=set()
            for i in range(2*size):
                task,k=deck.next()
                if i%10<5:
                    seen.add(task)
                    row=all_ids[task]
                    assert row["band"]==level and row["index"]<size//5
                counts["progressive"]+=1
            assert len(seen)==size and previous<seen
            previous=seen
    return dict(counts)


def check():
    if not __debug__: raise RuntimeError("Run without -O")
    pool,val=prepare()
    reg=archived_files(OUT/"registration.json",configuration())
    if digest(OUT/"registration.json") != read(OUT/"admission.json")["registration"]:
        raise ValueError("Service course registration changed")
    keys=set()
    # Dry-run every branch transition. The real trainer and greedy evaluators are never entered.
    def fake(cfg,*unused):
        keys.add(s.night.key(cfg))
        return {"service":{str(i):{k:{"qualified":0} for k in TYPES} for i in range(1,5)}}
    with s.study_root(), patch.object(s,"TARGET") as target:
        assert s.night.HERE==s.measure.HERE==s.family_report.HERE==OUT
        with patch.object(s,"point") as stopped:
            target.exists.return_value=True
            assert s.compare(s.PILOT,reg,pool,None,None) is None
            stopped.assert_not_called()
        target.exists.return_value=False
        with patch.object(s,"point",fake):
            for spec in (s.PILOT,*s.PAIRS):
                log=s.compare(spec,reg,pool,None,None)
                assert len(log)==len(s.BUDGETS)*(3 if spec==s.PILOT else 2)
        with patch.object(s,"point",return_value=None) as end:
            assert s.compare(s.PILOT,reg,pool,None,None) is None and end.call_count==1
    assert s.night.HERE==s.measure.HERE==s.family_report.HERE==ROOT
    assert len(keys)==15
    witnesses=read(OUT/"witnesses.json")
    tapes=[dict(name=x["name"],steps=x["feasible_length"],commands=witnesses[x["task_id"]],
                shortest=x["feasible_length"],success=1,services=x["required"],bumps=0) for x in val]
    ok=s.assess(val,tapes)
    assert s.advance(1,20,ok)==(2,20)
    ok["1"]["skip"]["qualified"]=7
    assert s.advance(1,20,ok)==(1,40)
    counts=trial(pool,reg)
    freeze(OUT/"schedule-check.json",dict(registration=digest(OUT/"registration.json"),
        counts=counts,training=False,training_bank=1960,all_new_sampled=True,
        validation_never_drawn=True,restore=True,branch_keys=len(keys),prefixes=list(s.PREFIXES),
        distinct_physical_inputs=read(OUT/"checks.json")["unique_inputs"],stop_at_target=True))
    print("checked",len(keys),"branches",counts,flush=True)
