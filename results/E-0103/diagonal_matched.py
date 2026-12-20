"""Перенос одинакового количества обновлений подготовки и независимый повтор стадии онлайн-GRPO."""
from pathlib import Path
import sys
import torch

from iterated_native import OUT as BANK,ONLINE
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course,digest,read
from service_diagonal_data import OUT as DIAG
from verify_series import evaluate

OUT=HERE/"diagonal-matched"
WARM="diagonal-raw-warm"
TARGET=HERE/"verified-target.json"
PAIRS=[(WARM,"diagonal-diagonal-warm"),("diagonal-raw-cold","diagonal-diagonal-cold")]


def sources():
    result={WARM:BANK/"models/expanded/models/warm/8192"}
    for mode,origin in (("diagonal","warm"),("raw","cold"),("diagonal","cold")):
        result[f"diagonal-{mode}-{origin}"]=DIAG/mode/origin/"models"/origin/"8192"
    return result


def registration():
    return dict(driver=digest(Path(__file__)),protocol=digest(DIAG/"registration.json"),check=digest(DIAG/"check.json"),
        nomination=digest(DIAG/"nominations.json"),source=digest(BANK/"training-registration-v2.json"),pairs=PAIRS,
        weights={k:digest(f/"weights.pt") for k,f in sources().items()},steps=8192,lr=.000025,device="cuda",seed=SEED,
        G=4,starts=16,online=ONLINE,code={n:digest(HERE/n) for n in ("own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        rule="Additional warm raw control at the exact same 8192 preparatory updates as all three nominees. For each pair, if modified beats raw on any threshold, choose highest dev, stage, then earlier among those thresholds. Repeat both from the same frozen weights at new online seed through that budget. Native greedy verification at 50/100.")


def check():
    spec=registration()
    limits=read(DIAG/"nominations.json")["nominees"]
    for k in ("batch","lr","steps","seed","device","T","online"):
        assert read(DIAG/"registration.json")[k]==read(BANK/"training-registration-v2.json")[k]
    assert read(DIAG/"registration.json")["weights"]==read(BANK/"training-registration-v2.json")["donor"]
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for k,path in sources().items():
        s=read(path/"summary.json")
        assert s["step"]==8192 and evaluate(path,s,ids,stages)==spec["weights"][k]
        assert s["config"]["arm"]==k.rsplit("-",1)[1]
        if k!=WARM: assert s["weights"]==limits[k]["weights"] and limits[k]["step"]==s["step"]
    course.register(OUT/"registration.json",spec)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),steps=8192,weights=spec["weights"],matched=True))
    print("Physical sources and all initial budgets verified",flush=True)


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"leaf-departures/complete.json").exists() and torch.cuda.is_available()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    course.register(OUT/"registration.json",registration())
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    sources_=sources()
    outcomes=read(DIAG/"complete.json")["outcomes"]
    raw=transfer(WARM,sources_[WARM],ONLINE)
    if TARGET.exists(): return
    outcomes.extend(dict(origin=WARM,**x) for x in raw)
    index={(x["origin"],x["budget"]):x for x in outcomes}
    assert len(index)==len(outcomes)==16
    for (name,b),x in index.items():
        f=HERE/"runs"/f"grpo-g4-{name}-s{SEED}-elite-transfer"/str(b)
        s=read(f/"summary.json")
        assert s["weights"]==digest(f/"weights.pt")==x["weights"]
        assert s["config"]["source_weights"]==digest(sources_[name]/"weights.pt")
        assert (s["dev"],s["stage"])==(x["dev"],x["stage"])
    selection={}
    for left,right in PAIRS:
        choices=[index[right,b] for b in ONLINE if index[right,b]["dev"]>index[left,b]["dev"]]
        if choices:
            best=max(choices,key=lambda p:(p["dev"],p["stage"],-p["budget"]))
            selection[right]=best["budget"]
    course.register(OUT/"selection.json",dict(seed=SEED,outcomes=outcomes,selection=selection))
    repeated=[]
    for b in ONLINE:
        for left,right in PAIRS:
            if b<=selection.get(right,0):
                for name in (left,right):
                    x,=transfer(name,sources_[name],[b],SEED+1)
                    if TARGET.exists(): return
                    repeated.append(dict(origin=name,**x))
    course.register(OUT/"complete.json",dict(selection=digest(OUT/"selection.json"),seed=SEED+1,repeated=repeated))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: main()
    else: raise SystemExit("Use --check or no arguments")
