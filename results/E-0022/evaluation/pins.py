"""Подготовить локальную привязку зарегистрированного повтора к файлам отбора."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repeat import RESULTS, BRANCH, sha, save, outdir


def read(p):
    return json.loads(p.read_bytes())


def prepare(run):
    b=RESULTS/BRANCH[run]
    r=b/"runs"
    pins={RESULTS/"E-0018/policy.py":"7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e"}
    training_drift={}
    if run=="Q03":
        weights=r/"Q02/frozen.pt"
        ref=r/"Q02/epoch-12.jsonl"
        meta=read(r/"Q02/inputs.json")
        for name,h in meta["sha256"].items():
            path=(RESULTS/"E-0020/itinerary/runs/I02/frozen.pt") if name=="frozen.pt" else b/name
            pins[path]=h
        pins[weights]="cc7dd28bac1bcc7772f266691624ba3a8674a13a17b6f33a8e0e488c38a85116"
        assert sha(r/"Q01/epoch-12.pt")==pins[weights]
    elif run=="H04":
        s=read(r/"H02/selected.json")
        weights=r/"H02/frozen.pt"
        ref=r/"H02"/f'rl-{s["update"]:02}.jsonl'
        meta=json.loads((r/"H02/run.jsonl").read_bytes().splitlines()[0])
        pins.update({b/name:h for name,h in meta["code"].items()})
        pins[weights]=s["weights"]
        pins[RESULTS/"E-0020/itinerary/policy_impl.py"]="699f538527294dee81890fc216d015c5416c05f82b37a20a89cc079d35ad31bf"
        assert sha(ref.with_suffix(".pt"))==s["weights"]
    elif run=="G04":
        chosen=read(r/"G02-selected.json")
        meta=read(r/"G02-started.json")
        weights=r/"frozen.pt"
        ref=r/(chosen["tag"]+"-dev.jsonl")
        for name,h in meta["code"].items():
            current=sha(b/name)
            if name in {"policy_impl.py","route_base.py"} or current==h:
                pins[b/name]=h
            else:
                training_drift[name]={"at_G02_start":h,"at_review":current}
        pins[weights]=chosen["sha256"]
        pins[RESULTS/"E-0020/itinerary/policy_impl.py"]=meta["inputs"]["route_src"]
        assert sha(r/(chosen["tag"]+".pt"))==pins[weights]
    elif run in {"F04","S04"}:
        if run=="F04":
            selected=read(r/"E21-F02/summary.json")
            u=str(selected["selected"])
            weights=r/"E21-F01"/("u"+u+".pt")
            ref=r/"E21-F02"/("u"+u+".jsonl")
            pins[weights]=selected["results"][u]["weights"]
            sources=read(r/"E21-F02/input.json")["code"]
        else:
            selected=read(b/"results.json")
            assert selected["primary_seed"]==230301
            weights=b/selected["weights"]
            phase=r/selected["selected"]
            ref=phase/"episodes.jsonl"
            meta=read(phase/"manifest.json")
            assert Path(meta["weights"]).resolve()==weights.resolve()
            pins[weights]=selected["weights_sha256"]
            assert pins[weights]==meta["weights_sha256"]
            pins[phase/"input.pt"]=meta["input_sha256"]
            sources=meta["sources"]
        for name,h in sources.items():
            path=RESULTS.parent/name
            assert sha(path)==h
            if path.is_relative_to(RESULTS):
                pins[path]=h
    else:
        raise ValueError(run)
    pins[ref]=sha(ref)
    assert all(sha(p)==h for p,h in pins.items())
    return {"run":run,"training_source_drift":training_drift,"seed_field":"seed" if run=="S04" else None,"weights":weights.relative_to(b).as_posix(),"reference":ref.relative_to(b).as_posix(),
            "sha256":{p.relative_to(RESULTS).as_posix():h for p,h in pins.items()}}


if __name__=="__main__":
    run=sys.argv[1]
    save(outdir(run)/(run+"-pins.json"),prepare(run))
