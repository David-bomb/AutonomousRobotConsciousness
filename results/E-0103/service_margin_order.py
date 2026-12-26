"""E-0103. Меняется только порядок открытия уже выпущенных учебных задач."""
from collections import defaultdict
from pathlib import Path
import pickle
import sys
import torch

import service_skills_course as base
from service_skills_maps import OUT, ROOT, digest, freeze, read
from service_skills_margin import counts, margins

DIR=OUT/"margin-order"
ORIGIN="sv1-order-by-margin"
CONTROL=OUT/"comparison-00.json"
SPEC=base.PILOT


def category(x):
    return x["band"],x["heading"],x["required"],x["side"]


def source():
    reg=read(OUT/"registration.json")
    assert read(OUT/"admission.json")["registration"]==digest(OUT/"registration.json")
    assert all(digest(ROOT/file)==value for file,value in reg["files"].items())
    pilot=read(CONTROL)
    assert pilot["spec"]==list(SPEC)
    refs=[p for p in pilot["points"] if p["config"]["arm"]=="progressive"]
    assert [p["config"]["budget"] for p in refs]==reg["budgets"]==list(base.BUDGETS)
    for p in refs:
        f=ROOT/p["folder"]
        assert p==read(f/"service-report.json") and digest(f/"weights.pt")==p["weights"]
        c=p["config"]
        assert c==base.settings(SPEC,"progressive",c["budget"],c["band"],c["prefix"],reg)
    return reg,refs


def registration():
    return dict(driver=digest(Path(__file__)),rules=digest(ROOT/"service_skills_margin.py"),
                oracle=digest(ROOT/"service_pair_deadlines.py"),control=digest(CONTROL),
                protocol=digest(OUT/"registration.json"),order=digest(DIR/"order.json"),
                pilot=list(SPEC),origin=ORIGIN,device="cuda",target=50,thresholds=list(base.BUDGETS),
                reward="log-linear-exp",optimizer="fresh Adam",lr=.000025,temperature=.25,
                rule="Within each training kind, band, heading, side and service sequence, sort by descending "
                     "minimum slack at first visits along the certified shortest route, then by fraction of open "
                     "first moves preserving any completion, then original index. Never reorder skip or native. "
                     "Same full sets and dynamic prefix sizes. Only the reordered training IDs reach the sampler. "
                     "Never supply margins, paths or simulator stocks to the network. Paired with frozen pilot. "
                     "Report actual exposure and both skill banks separately from dev; stop on verified target.")


def ordered(pools,ids):
    result={**pools}
    assert set(ids)==set(base.TYPES)-{"skip"}
    for kind,sequence in ids.items():
        by_id={x["task_id"]:x for x in pools[kind]}
        assert len(by_id)==len(sequence)==200 and set(sequence)==set(by_id)
        result[kind]=[by_id[k] for k in sequence]
        assert list(map(category,pools[kind]))==list(map(category,result[kind]))
    assert result["skip"]==pools["skip"] and result["native"]==pools["native"]
    return result


def config(reg,band,prefix,budget):
    cfg=base.settings(SPEC,"progressive",budget,band,prefix,reg)
    return dict(cfg,origin=ORIGIN,order_registration=digest(DIR/"registration.json"))


def check():
    reg,refs=source()
    pools=read(OUT/"train-pools.json")
    witnesses=read(OUT/"witnesses.json")
    assert digest(OUT/"witnesses.json")==read(OUT/"pilot-audit/margins.json")["witnesses"]
    ids={}
    values={}
    for kind in base.TYPES:
        if kind=="skip": continue
        grouped=defaultdict(list)
        for x in pools[kind]:
            tid=x["task_id"]
            assert "train" in x["name"]
            stats=counts(x)
            values[tid]=(margins(x,witnesses[tid]),stats["feasible"]/stats["moves"])
            grouped[category(x)].append(tid)
        for group in grouped.values():
            group.sort(key=values.get,reverse=True)
        ids[kind]=[grouped[category(x)].pop(0) for x in pools[kind]]
    adjusted=ordered(pools,ids)
    freeze(DIR/"order.json",ids)
    freeze(DIR/"registration.json",registration())
    decks=[base.SkillDeck(p,SPEC[-1]) for p in (pools,adjusted)]
    all_train={x["task_id"] for group in pools.values() for x in group}
    validation={x["task_id"] for group in read(OUT/"validation.json").values() for x in group}
    assert len(all_train)==1960 and len(validation)==200 and all_train.isdisjoint(validation)
    report=[]
    for band in range(1,5):
        old,new=set(),set()
        for i,prefix in enumerate(base.PREFIXES):
            cfg=config(reg,band,prefix,base.BUDGETS[i])
            assert {k:v for k,v in cfg.items() if k not in ("origin","order_registration")}=={
                k:v for k,v in base.settings(SPEC,"progressive",base.BUDGETS[i],band,prefix,reg).items() if k!="origin"}
            assert all(base.night.key(cfg)!=base.night.key(p["config"]) for p in refs)
            for d in decks: d.begin_block(cfg)
            def selection(d):
                return {u for k in base.TYPES for u in d.by_band[k,band][:prefix//5]}
            a,b=map(selection,decks)
            assert len(a)==len(b)==prefix and old<a and new<b
            if prefix==250: assert a==b
            old,new=a,b
            def summary(items):
                sample=[values[u] for u in sorted(items) if u in values]
                assert len(sample)==prefix*4//5
                return dict(n=len(sample),slack=sum(x[0] for x in sample)/len(sample),
                            zero=sum(x[0]==0 for x in sample),safe_fraction=sum(x[1] for x in sample)/len(sample))
            report.append(dict(band=band,prefix=prefix,common=len(a&b),control=summary(a),ordered=summary(b)))
            for d,valid in zip(decks,(a,b),strict=True):
                for j in range(200):
                    if j==80:
                        copy=pickle.loads(pickle.dumps(d))
                        copy.begin_block(cfg)
                    task,k=d.next()
                    assert task in all_train
                    if k!="native" and k!="retry": assert task in valid
                    if j>=80: assert copy.next()==(task,k)
                    if j%5==1:
                        d.weak.add(task)
                        if j>=80: copy.weak.add(task)
    freeze(DIR/"check.json",dict(registration=digest(DIR/"registration.json"),training=False,draws=8000,
                                  controls="same stratum at every slot",prefixes=report))
    print("Order check OK",report[0],report[4])


def run():
    if base.TARGET.exists() or (DIR/"complete.json").exists(): return
    reg,refs=source()
    receipt=read(DIR/"admission.json")
    assert digest(DIR/"check.json")==receipt["check"]
    assert digest(DIR/"registration.json")==read(DIR/"check.json")["registration"]==receipt["registration"]
    assert registration()==read(DIR/"registration.json")
    assert (OUT/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    pools=ordered(read(OUT/"train-pools.json"),read(DIR/"order.json"))
    rows={x["task_id"]:x for group in pools.values() for x in group}
    held=[x for group in read(OUT/"validation.json").values() for x in group]
    band,prefix=1,20
    results=[]
    with base.study_root():
        for ref,b in zip(refs,base.BUDGETS,strict=True):
            if base.TARGET.exists(): return
            cfg=config(reg,band,prefix,b)
            point=base.point(cfg,reg,pools,rows,held,SPEC[0])
            if point is None: return
            assert read(ROOT/point["folder"]/"summary.json")["initial_dev"]==read(ROOT/ref["folder"]/"summary.json")["initial_dev"]
            results.append(dict(budget=b,control=ref["folder"],ordered=point))
            band,prefix=base.advance(band,prefix,point["service"])
    freeze(DIR/"complete.json",dict(registration=receipt["registration"],results=results))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: run()
    else: raise SystemExit("Expected --check or no arguments")
