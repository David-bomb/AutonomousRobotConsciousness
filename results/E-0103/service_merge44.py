"""Перенос между тремя родственными сетями. Никакого ансамбля во время поездки."""
from pathlib import Path
import sys
import torch

from frontier import probes
from frontier_data import FOLDER
import measure
from own_grpo_transfer import transfer
from policy_impl import Navigator
from protocol import HERE, SEED,course,digest,read
from service_leader43_train import SOURCES
from service_window_training import diff, state,limit,ONLINE,TARGET
from unittest.mock import patch
from verify_series import evaluate

OUT=HERE/"related44"
SOURCES44={**SOURCES,"leader":HERE/"runs/grpo-g4-window-first-128-s95002-elite-transfer/1024"}
INPUTS=("leader","first","second")
DESIGN={**{f"{arm}-{i}":{arm:1-i/4,"leader":i/4} for arm in ("first","second") for i in (1,2,3)},
        **{f"{arm}-delta":{arm:1,"leader":1,"long":-1} for arm in ("first","second")},
        "both":{"first":.5,"second":.5},"both-delta":{"first":.5,"second":.5,"leader":1,"long":-1}}


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={k:digest(f/"weights.pt") for k,f in SOURCES44.items()},
        design=DESIGN,controls=INPUTS,held=digest(FOLDER/"probe.json"),train=digest(FOLDER/"train.json"),
        code={f:digest(HERE/f) for f in ("service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        rule="Construct ten networks from fully matched architecture and common ancestry. Transfer the change restricted to 18 service columns or blend full states in float64, casting once. A single greedy Navigator per evaluation. Nominate best dev/stage/lower bumps and held40/d32/d16 among synthesized snapshots. Prepare no optimizer updates. Online from nominees and three direct controls: identical fresh GRPO with only the same 18 columns trainable, all eight logits. Repeat strongest above 44 with original 44 control on next seed to best budget. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)


def synthesize(sources,blend):
    assert sum(blend.values())==1
    result={}
    for name,w in sources["leader"].items():
        result[name]=sum(sources[k][name].double()*a for k,a in blend.items()).to(w.dtype)
        assert torch.isfinite(result[name]).all()
    return result


def check():
    torch.set_num_threads(1)
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for k,f in SOURCES44.items():
        s=read(f/"summary.json")
        assert s["dev"]==(44 if k=="leader" else 43)
        assert evaluate(f,s,ids,stages)==digest(f/"weights.pt")==read(f/"dev-native-cpu-replay.json")["weights"]
    sources={k:state(v) for k,v in SOURCES44.items()}
    changed=diff(sources["long"],sources["leader"])
    assert 0<changed<=2304
    net=Navigator()
    for k,mix in DESIGN.items():
        out=synthesize(sources,mix)
        net.load_state_dict(out)
        if k.endswith("-delta"):
            source=k[:-6]
            ref=sources[source] if source!="both" else synthesize(sources,DESIGN["both"])
            assert 0<diff(ref,out)<=2304
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,models=len(DESIGN)))
    print(read(OUT/"check.json"),flush=True)


def nominate():
    data={k:state(v) for k,v in SOURCES44.items()}
    held=read(FOLDER/"probe.json")
    results={}
    for key,mix in DESIGN.items():
        folder=OUT/"candidates"/key
        cfg=dict(arm=key,budget=0,coefficients=mix,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        saved=folder/"weights.pt"
        net=Navigator()
        net.load_state_dict(synthesize(data,mix))
        net.eval().cuda()
        if not saved.exists():course.trainer.freeze(net,saved)
        assert all(torch.equal(v.cpu(),net.state_dict()[k].cpu()) for k,v in state(folder).items())
        if not (folder/"summary.json").exists():
            with torch.inference_mode():s=measure.measure(net,saved,folder)
            s.update(config=cfg,probe=probes(folder,saved,held))
            course.register(folder/"summary.json",s)
            measure.event(folder,"weight-merge-measured",dict(dev=s["dev"],stage=s["stage"],held_native=s["probe"]["native"]["wins"],weights=s["weights"]))
        p=read(folder/"summary.json")
        assert p["weights"]==digest(saved)
        results[key]=dict(arm=key,dev=p["dev"],stage=p["stage"],bumps=p["bumps"],weights=p["weights"],
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")})
    dev=max(results,key=lambda k:(results[k]["dev"],results[k]["stage"],-results[k]["bumps"]))
    held=max(results,key=lambda k:tuple(results[k][m] for m in ("native","d32","d16")))
    picks=list(dict.fromkeys([dev,held]))
    course.register(OUT/"nominations.json",dict(points=results,best_dev=dev,best_held=held,picks=picks))


def online(key,b,seed):
    donor=SOURCES44[key] if key in INPUTS else OUT/"candidates"/key
    old=measure.initialize
    def initialize(origin,selected):
        learner=old(origin,selected)
        assert not learner.optim.state and all(g["weight_decay"]==0 for g in learner.optim.param_groups)
        limit(learner.net)
        return learner
    tag="related44-"+key
    with patch.object(measure,"initialize",initialize):
        p,=transfer(tag,donor,[b],seed)
    path=HERE/"runs"/f"grpo-g4-{tag}-s{seed}-elite-transfer"/str(b)
    change=diff(state(donor),state(path))
    report=dict(origin=tag,source=key,seed=seed,changed=change,**p)
    course.register(OUT/"online"/f"{tag}-{seed}-{b}.json",report)
    return report


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"window-returns/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    if not (OUT/"nominations.json").exists():nominate()
    chosen=read(OUT/"nominations.json")["picks"]
    results=[]
    for b in ONLINE:
        for key in (*INPUTS,*chosen):
            results.append(online(key,b,SEED))
            if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    repeat=[]
    if best["dev"]>44:
        for b in ONLINE:
            for key in dict.fromkeys(("leader",best["source"])):
                repeat.append(online(key,b,SEED+1))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=results,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else:raise SystemExit("Use --check or no arguments")
