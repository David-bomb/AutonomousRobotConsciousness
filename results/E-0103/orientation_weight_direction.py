"""Проверить масштаб общего шага 34→37 и отдельно разность двух подготовок на одинаковых примерах."""
from pathlib import Path
import random
from unittest.mock import patch
import torch
from archive_achieved_peak import PARENT as PREVIOUS
from frontier_data import FOLDER
import measure_source_synthesis as baseline
from orientation37_sources import OUT as PROFILE
from orientation37_transfer import PARENT,OUT as ONLINE37
from own_grpo_transfer import transfer
from paired_policy_student import OUT as NATIVE
from protocol import HERE,SEED,course,digest,read
from retry_candidates import rides
from same_parent_weight_means import make
from service_specialists import OUT as EARLIER

OUT=HERE/"orientation-weight-direction"
STEPS=(4096,16384,65536,131072)


def register():
    pure={"ancestor":PREVIOUS,"oriented":PARENT,"native":NATIVE/"hard/models/warm/128"}
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    split={"fit":[],"selection":[]}
    for f in sorted({r["family"] for r in tasks.values()}):
        opts=sorted(t for t,r in tasks.items() if r["family"]==f)
        deck=random.Random("E103-orientation-direction/"+f).sample(opts,48)
        split["fit"].extend(deck[:24])
        split["selection"].extend(deck[24:])
    recipes={k:{k:1.} for k in pure}
    for label,w in (("050",.5),("075",.75),("125",1.25),("150",1.5)):
        recipes["progress-"+label]={"ancestor":1-w,"oriented":w}
    for label,w in (("minus050",-.5),("minus025",-.25),("plus025",.25),("plus050",.5)):
        recipes["contrast-"+label]={"oriented":1+w,"native":-w}
    spec=dict(code=digest(Path(__file__)),preparation=digest(PARENT/"dev-native-cpu-replay.json"),validation=digest(ONLINE37/"complete.json"),
              train=digest(FOLDER/"train.json"),weights={k:digest(f/"weights.pt") for k,f in pure.items()},
              recipes=recipes,sources={k:f.relative_to(HERE).as_posix() for k,f in pure.items()},split=split,
              arithmetic=digest(HERE/"same_parent_weight_means.py"),seed=SEED,online=STEPS,
              design="Take fixed 128-update matched preparatory checkpoints: unrotated dev30 and oriented dev37 from common "
              "online34. First scale the full parameter step from 34 toward 37 by .5/.75/1.25/1.5. Second, adjust dev37 "
              "along the difference oriented-minus-unrotated by -.5/-.25/+.25/+.5. Eight predetermined recipes, no fitting "
              "on dev. Use the existing FP64 full-network implementation and require exact CPU/CUDA equality after casting. "
              "Evaluate all on a 240-map, family-stratified original training panel; confirm the top two per family of recipes "
              "and all three pure references on a disjoint 240-map original training panel. These are training geometries and "
              "some participated in prior synthesis experiments. Nominate at most one mixture that matches its 37 parent "
              "on both panels and exceeds it on one, by second panel then first then stable recipe order. Measure its true single "
              "native dev/stage and held40; open a separate CUDA GRPO transfer only for dev>=37 or dev>=35 and held40>=14. "
              "Compare with archived ordinary transfer from dev37. No mixing or reranking actions at deployment.")
    course.register(OUT/"registration.json",spec)
    return spec,tasks


@torch.inference_mode()
def screen():
    torch.set_num_threads(1)
    spec,tasks=register()
    states={k:torch.load(HERE/f/"weights.pt",map_location="cpu",weights_only=True)["state"] for k,f in spec["sources"].items()}
    # Signed recipes must recover both endpoints before trying intermediate coefficients.
    for endpoint,recipe in (("oriented",{"ancestor":-0.,"oriented":1.}),("native",{"oriented":0.,"native":1.})):
        net=make("check",dict(recipes={"check":recipe}),states)
        assert all(torch.equal(v,states[endpoint][k]) for k,v in net.state_dict().items())
    archived={}
    for name,folder in (("ancestor",EARLIER/"leader34/train"),("oriented",PROFILE/"train")):
        archived[name]={v["name"]:v for f in folder.glob("*.json") for v in read(f)}
        assert len(archived[name])==960
    def point(name,part):
        ids=spec["split"][part]
        if name in archived: rs=[archived[name][tasks[t]["name"]] for t in ids]
        else:
            net=make(name,spec,states)
            dest=OUT/"candidates"/name
            dest.mkdir(parents=True,exist_ok=True)
            path=dest/"weights.pt"
            if not path.exists(): course.trainer.freeze(net,path)
            frozen=torch.load(path,map_location="cpu",weights_only=True)["state"]
            assert all(torch.equal(v,frozen[k]) for k,v in net.state_dict().items())
            rs=[]
            for i in range(0,len(ids),20):
                group=[tasks[t] for t in ids[i:i+20]]
                f=dest/part/f"{i:04d}.json"
                if not f.exists(): course.register(f,rides(net,group,0.,SEED))
                batch=read(f)
                assert [v["name"] for v in batch]==[r["name"] for r in group]
                rs.extend(batch)
        return dict(n=len(rs),wins=sum(v["success"] for v in rs),reward=sum(v["actual_return"] for v in rs),commands=sum(v["steps"] for v in rs))
    rank=lambda p:(p["wins"],p["reward"],-p["commands"])
    fits={}
    for name in spec["recipes"]:
        if (HERE/"verified-target.json").exists(): return
        fits[name]=point(name,"fit")
    keys=[key for family in ("progress","contrast") for key in sorted((q for q in fits if q.startswith(family)),
                      key=lambda q:rank(fits[q]),reverse=True)[:2]]
    val={}
    for name in [*states,*keys]:
        if (HERE/"verified-target.json").exists(): return
        val[name]=point(name,"selection")
    a,b=fits["oriented"]["wins"],val["oriented"]["wins"]
    eligible=[k for k in keys if fits[k]["wins"]>=a and val[k]["wins"]>=b and (fits[k]["wins"]>a or val[k]["wins"]>b)]
    nominee=max(eligible,key=lambda k:(rank(val[k]),rank(fits[k]))) if eligible else None
    course.register(OUT/"screen.json",dict(registration=digest(OUT/"registration.json"),fit=fits,selection=val,nominee=nominee))
    gate=False
    if nominee is not None:
        with patch.object(baseline,"OUT",OUT): baseline.main()
        chosen=read(OUT/"candidates"/nominee/"baseline-check.json")
        gate=chosen["dev"]>=37 or (chosen["dev"]>=35 and chosen["held"]["native"]["wins"]>=14)
    course.register(OUT/"decision.json",dict(screen=digest(OUT/"screen.json"),nominee=nominee,online_eligible=gate))
    print("Fixed matched weight directions",{k:v["wins"] for k,v in fits.items()},{k:v["wins"] for k,v in val.items()},nominee,gate,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec,_=register()
    d=read(OUT/"decision.json")
    assert d["online_eligible"] and torch.cuda.is_available()
    folder=OUT/"candidates"/d["nominee"]
    results=transfer("orientation-direction",folder,STEPS)
    if (HERE/"verified-target.json").exists(): return
    base=read(ONLINE37/"complete.json")["outcomes"]["standard"]
    hits=[p for p,c in zip(results,base,strict=True) if p["dev"]>max(37,c["dev"])]
    rep=None
    if hits:
        best=max(hits,key=lambda p:(p["dev"],p["stage"],-p["budget"]))
        rep=transfer("orientation-direction",folder,[b for b in STEPS if b<=best["budget"]],SEED+1)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),control=base,outcomes=results,repeat=rep))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--screen"]: screen()
    else: main()
