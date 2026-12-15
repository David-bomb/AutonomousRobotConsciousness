"""Перенести одного донора с навыком сервиса, сильного общего донора и их синтез в один курс GRPO."""
from pathlib import Path
import random
import sys

import torch
from frontier_data import FOLDER
import measure
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read
from replay_leader import replay
from retry_candidates import rides
from same_parent_weight_means import make
from service_specialists import OUT as SOURCES

OUT = HERE/"service-source-transfer"
BUDGETS = (4096,16384,65536,131072)


def register():
    study=read(SOURCES/"result.json")
    meta=read(SOURCES/"registration.json")["actors"]
    score=study["summaries"]
    special=study["nominee"]
    broad=max(score,key=lambda k:(score[k]["train"]["all"]["wins"],score[k]["held"]["all"]["wins"]))
    labels={"ancestor":"leader34","service":special,"broad":broad}
    assert len(set(labels.values()))==3 and special
    sources={k:meta[t]["path"] for k,t in labels.items()}
    weights={k:meta[t]["weights"] for k,t in labels.items()}
    for k,f in sources.items():
        assert read(HERE/f/"dev-native-cpu-replay.json")["weights"]==weights[k]==digest(HERE/f/"weights.pt")
    used=set()
    for name,key in (("module-merge","split"),("elite-weight-merge","split"),("same-parent-weight-means","splits")):
        for ids in read(HERE/name/"registration.json")[key].values(): used.update(ids)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    split={"fit":[],"selection":[]}
    for family in sorted({r["family"] for r in tasks.values()}):
        opts=sorted(t for t,r in tasks.items() if r["family"]==family and t not in used)
        deck=random.Random("E103-native-service-synthesis/"+family).sample(opts,24)
        split["fit"].extend(deck[:12])
        split["selection"].extend(deck[12:])
    recipes={k:{k:1.} for k in sources}
    recipes.update({"broad-service":{"broad":.5,"service":.5},"broad-leader":{"broad":.5,"ancestor":.5},
                    "service-leader":{"service":.5,"ancestor":.5},"three":{"ancestor":1/3,"broad":1/3,"service":1/3}})
    spec=dict(driver=digest(Path(__file__)), donor_selection=digest(SOURCES/"result.json"), sources=sources,
              weights=weights, recipes=recipes, split=split, train=digest(FOLDER/"train.json"), budgets=BUDGETS,
              seed=SEED, optimizer=digest(HERE/"own_grpo_transfer.py"), average=digest(HERE/"same_parent_weight_means.py"),
              design="Same standard G4/16-start GRPO, .25 temperature, fresh Adam lr .000025 and regular 720-task course "
              "from three independently replayed online weights: the overall dev34, the registered native-service nominee, and the strongest "
              "overall native-training source among the audited candidates. Keep all three pure online comparisons regardless of mixture "
              "results. Four fixed convex parameter means, computed in float64 on CUDA and equal to CPU after casting. "
              "Screen on two disjoint native training panels of 120, both excluded from the three previous weight-mixture panels. "
              "Pure policies previously evaluated on full training set. Fit selects top two mixtures; confirmation opens at most one "
              "if it matches the best pure on both panels and beats that best on at least one. Then same native dev/stage check and "
              "online training as the pure arms. Only a single unmodified greedy network enters evaluation. "
              "All admitted arms receive 4096/16384/65536 new commands; the best non-ancestor and its ancestor continue to 131072. "
              "If any new online point beats 34 and its same-budget ancestor repeat the strongest and the ancestor with seed+1.")
    course.register(OUT/"registration.json",spec)
    return spec,tasks


@torch.inference_mode()
def screen():
    if (HERE/"verified-target.json").exists() or (OUT/"screen.json").exists(): return
    torch.set_num_threads(1)
    spec,tasks=register()
    states={k:torch.load(HERE/f/"weights.pt",map_location="cpu",weights_only=True)["state"] for k,f in spec["sources"].items()}
    pure_logs={}
    original=read(SOURCES/"registration.json")["actors"]
    for k,f in spec["sources"].items():
        tag=next(t for t,m in original.items() if m["path"]==f)
        pure_logs[k]={r["name"]:r for file in (SOURCES/tag/"train").glob("*.json") for r in read(file)}
        assert len(pure_logs[k])==960
    def point(k,part):
        ids=spec["split"][part]
        if k in states:
            rs=[pure_logs[k][tasks[t]["name"]] for t in ids]
        else:
            root=OUT/"candidates"/k
            root.mkdir(parents=True,exist_ok=True)
            net=make(k,spec,states)
            path=root/"weights.pt"
            if not path.exists(): course.trainer.freeze(net,path)
            ck=torch.load(path,map_location="cpu",weights_only=True)["state"]
            assert all(torch.equal(v,ck[n]) for n,v in net.state_dict().items())
            rs=[]
            for i in range(0,len(ids),20):
                group=[tasks[t] for t in ids[i:i+20]]
                file=root/part/f"{i:03d}.json"
                if not file.exists(): course.register(file,rides(net,group,0.,SEED))
                batch=read(file)
                assert [r["name"] for r in batch]==[r["name"] for r in group]
                rs.extend(batch)
        return dict(wins=sum(r["success"] for r in rs),reward=sum(r["actual_return"] for r in rs),steps=sum(r["steps"] for r in rs))
    rank=lambda r:(r["wins"],r["reward"],-r["steps"])
    fit={k:point(k,"fit") for k in spec["recipes"]}
    top=sorted((k for k in fit if k not in states),key=lambda k:rank(fit[k]),reverse=True)[:2]
    selection={k:point(k,"selection") for k in [*states,*top]}
    a=max(fit[k]["wins"] for k in states)
    b=max(selection[k]["wins"] for k in states)
    eligible=[k for k in top if fit[k]["wins"]>=a and selection[k]["wins"]>=b and (fit[k]["wins"]>a or selection[k]["wins"]>b)]
    nominee=max(eligible,key=lambda k:(rank(selection[k]),rank(fit[k]))) if eligible else None
    course.register(OUT/"screen.json",dict(registration=digest(OUT/"registration.json"),fit=fit,selection=selection,nominee=nominee))
    print("Selected source means",fit,selection,"nominated",nominee,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec,_=register()
    if not (OUT/"screen.json").exists(): screen()
    mix=read(OUT/"screen.json")["nominee"]
    sources={k:HERE/f for k,f in spec["sources"].items()}
    if mix:
        folder=OUT/"candidates"/mix
        path=folder/"weights.pt"
        if not (folder/"summary.json").exists():
            from policy_impl import Navigator
            net=Navigator().eval().cuda()
            net.load_state_dict(torch.load(path,map_location="cuda",weights_only=True)["state"])
            with torch.inference_mode(): r=measure.measure(net,path,folder)
            course.register(folder/"summary.json",dict(r,config=dict(budget=0)))
        replay(folder)
        sources["synthesis"]=folder
    outputs=[]
    def point(k,b,seed):
        r=transfer("selected-source-"+k,sources[k],(b,),seed)[0]
        outputs.append(dict(source=k,seed=seed,**r))
        return (HERE/"verified-target.json").exists()
    rank=lambda r:(r["dev"],r["stage"],-r["budget"])
    for b in BUDGETS[:3]:
        for k in sources:
            if point(k,b,SEED): return
    best=max((r for r in outputs if r["source"]!="ancestor" and r["budget"]==BUDGETS[2]),key=rank)
    for k in ("ancestor",best["source"]):
        if point(k,BUDGETS[-1],SEED): return
    reference={r["budget"]:r["dev"] for r in outputs if r["source"]=="ancestor"}
    gains=[r for r in outputs if r["source"]!="ancestor" and r["dev"]>max(34,reference[r["budget"]])]
    if gains:
        best=max(gains,key=rank)
        for b in BUDGETS:
            for k in ("ancestor",best["source"]):
                if point(k,b,SEED+1): return
            if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),points=outputs))


if __name__=="__main__":
    if sys.argv[1:]==["--screen"]: screen()
    else: main()
