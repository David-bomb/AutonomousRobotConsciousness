"""Синтезировать одиночную сеть из коротких продолжений одних и тех же проверенных весов 34."""
from collections import defaultdict
from pathlib import Path
import random

import torch

from archive_achieved_peak import PARENT
from frontier_data import FOLDER
import measure
from own_grpo_transfer import transfer
from policy_impl import Navigator
from protocol import HERE,SEED,course,digest,read
from replay_leader import replay
from retry_candidates import rides

OUT=HERE/"same-parent-weight-means"
TYPES={"achieved34-service-goals":"service","achieved34-detour-order":"detour",
       "achieved34-distances":"distance","achieved34-rollouts":"rollout"}
ONLINE=(4096,16384,65536,131072)


def register():
    panels=[read(HERE/k/"registration.json")["split"] for k in ("module-merge","elite-weight-merge")]
    used={t for panel in panels for ids in panel.values() for t in ids}
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    split={"fit":[],"selection":[]}
    for family in sorted({r["family"] for r in rows.values()}):
        ids=sorted(t for t,r in rows.items() if t not in used and r["family"]==family)
        draw=random.Random("E103-related34-mix/"+family).sample(ids,24)
        split["fit"].extend(draw[:12])
        split["selection"].extend(draw[12:])
    roster=read(HERE/"through-first-service/inventory.json")["folders"]
    assert read(PARENT/"dev-native-cpu-replay.json")["dev"]==34
    parent=PARENT.relative_to(HERE).as_posix()
    controls={"ancestor":parent}
    groups=defaultdict(list)
    for folder in sorted(roster):
        p=HERE/folder
        s=read(p/"summary.json")
        c=s["config"]
        if c["origin"] not in TYPES or c["seed"]!=SEED: continue
        band=TYPES[c["origin"]]
        if band=="rollout":
            use=c["budget"]==32768 and c["group"]*c["starts_per_batch"]==64
        else: use=c["budget"]==16384
        if not use: continue
        assert read(HERE/"baselines"/f"{c['origin']}-{SEED}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        key=f"{band}-{len(groups[band])+1}"
        groups[band].append(key)
        controls[key]=folder
    assert {k:len(v) for k,v in groups.items()}==dict(detour=3,distance=3,rollout=4,service=3)
    recipes={k:{k:1.} for k in controls}
    for g,ids in groups.items():
        recipes["half-"+g]=dict(ancestor=.5,**{k:.5/len(ids) for k in ids})
    for name,w in (("half-all",.5),("all-groups",0.)):
        recipes[name]={"ancestor":w,**{k:(1-w)/(len(groups)*len(ids)) for ids in groups.values() for k in ids}}
    spec=dict(code=digest(Path(__file__)),roster=digest(HERE/"through-first-service/inventory.json"),bank=digest(FOLDER/"train.json"),
              sources=controls,weights={k:digest(HERE/f/"weights.pt") for k,f in controls.items()},groups=groups,
              splits=split,recipes=recipes,device="fixed weight arithmetic on CUDA, CPU native screen, CUDA online GRPO",
              design="All 13 short warm continuations were initialized by the exact same online34. Include every first-budget service/distance/detour arm and all four 64-ride rollout sizes, regardless of score. Compare six fixed full-network float64 means recast into the original Navigator: half ancestor plus one group mean, half ancestor plus all four equally weighted group means, or just those four group means. Screen all six and all 14 unmodified references on 120 original training maps. Confirm top three mixtures and every pure source on 120 other original maps. The 240 screening maps were excluded from both previous weight-synthesis screens. An eligible mixture must match or exceed the best pure finish count on both panels and strictly beat it on at least one. Nominate one by second panel then first, then native return and lower steps. Only the nominated frozen single actor gets evaluated on fixed dev/stage in the serial transfer, then regular G4/16-start GRPO. No inference-time averaging.")
    course.register(OUT/"registration.json",spec)
    return rows,spec


def make(key,spec,states):
    net=Navigator().eval()
    recipe=spec["recipes"][key]
    if key in states:
        net.load_state_dict(states[key])
    else:
        merged={}
        for name,value in states["ancestor"].items():
            terms=[(states[k][name],w) for k,w in recipe.items() if w]
            def mix(device):
                z=torch.zeros_like(value,device=device,dtype=torch.float64)
                for v,w in terms: z+=v.to(device=device,dtype=torch.float64)*w
                return z.to(device="cpu",dtype=value.dtype)
            merged[name]=mix("cuda")
            assert torch.equal(merged[name],mix("cpu"))
        net.load_state_dict(merged)
    return net


@torch.inference_mode()
def screen():
    if (HERE/"verified-target.json").exists() or (OUT/"screen.json").exists(): return
    torch.set_num_threads(1)
    rows,spec=register()
    states={k:torch.load(HERE/f/"weights.pt",map_location="cpu",weights_only=True)["state"] for k,f in spec["sources"].items()}
    def point(k,tag):
        net=make(k,spec,states)
        root=OUT/"candidates"/k
        root.mkdir(parents=True,exist_ok=True)
        weights=root/"weights.pt"
        if not weights.exists(): course.trainer.freeze(net,weights)
        ck=torch.load(weights,map_location="cpu",weights_only=True)["state"]
        assert all(torch.equal(v,ck[n]) for n,v in net.state_dict().items())
        records=[]
        maps=[rows[t] for t in spec["splits"][tag]]
        for i in range(0,len(maps),20):
            file=root/tag/f"{i:03d}.json"
            if not file.exists(): course.register(file,rides(net,maps[i:i+20],0.,SEED))
            rr=read(file)
            assert [r["name"] for r in rr]==[r["name"] for r in maps[i:i+20]]
            records.extend(rr)
        return dict(wins=sum(r["success"] for r in records),reward=sum(r["actual_return"] for r in records),
                    steps=sum(r["steps"] for r in records),n=len(records),weights=digest(weights))
    fit={}
    rank=lambda r:(r["wins"],r["reward"],-r["steps"])
    for k in spec["recipes"]:
        if (HERE/"verified-target.json").exists(): return
        fit[k]=point(k,"fit")
    top=sorted((k for k in fit if k not in states),key=lambda k:rank(fit[k]),reverse=True)[:3]
    selection={}
    for k in [*states,*top]:
        if (HERE/"verified-target.json").exists(): return
        selection[k]=point(k,"selection")
    a=max(fit[k]["wins"] for k in states)
    b=max(selection[k]["wins"] for k in states)
    eligible=[k for k in top if fit[k]["wins"]>=a and selection[k]["wins"]>=b and (fit[k]["wins"]>a or selection[k]["wins"]>b)]
    winner=max(eligible,key=lambda k:(selection[k]["wins"],fit[k]["wins"],selection[k]["reward"],-selection[k]["steps"])) if eligible else None
    course.register(OUT/"screen.json",dict(registration=digest(OUT/"registration.json"),fit=fit,selection=selection,winner=winner))
    if winner is None: course.register(OUT/"complete.json",dict(screen=digest(OUT/"screen.json"),reason="No fixed mean beat the pure-source controls on both panels under the registered rule"))
    print("Related online34 means",a,b,[(k,fit[k]["wins"],selection[k]["wins"]) for k in top],"eligible",winner,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    if not (OUT/"screen.json").exists(): screen()
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    nominee=read(OUT/"screen.json")["winner"]
    assert nominee
    folder=OUT/"candidates"/nominee
    path=folder/"weights.pt"
    net=Navigator().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
    torch.set_num_threads(1)
    if not (folder/"summary.json").exists():
        with torch.inference_mode(): r=measure.measure(net.cuda(),path,folder)
        course.register(folder/"summary.json",dict(r,config=dict(budget=0),weights=digest(path)))
    replay(folder)
    results=transfer("same-parent-mean",folder,ONLINE)
    if not (HERE/"verified-target.json").exists(): course.register(OUT/"complete.json",dict(screen=digest(OUT/"screen.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--screen"]: screen()
    else: main()
