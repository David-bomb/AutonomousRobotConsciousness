"""Можно ли собрать новые финиши на прежде непройденных учебных картах за счёт ориентации."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch

from frontier_data import FOLDER, shape
from native_success_inventory import OUT as ARCHIVE
from native_suffix_probe import PARENT
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed

OUT = HERE/"orientation-exploration"


@torch.inference_mode()
def collect(net,row,seeds):
    envs=[course.CourseRide(row) for _ in seeds]
    generators=[random.Random(seed) for seed in seeds]
    active=list(range(len(envs)))
    cache={}
    while active:
        views=[envs[i].view() for i in active]
        fresh=list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            for start in range(0,len(fresh),32):
                part=fresh[start:start+32]
                logits=net(*batch([encode(v) for v in part],"cpu"))
                cdfs=(logits/.25).softmax(1).double().cumsum(1).tolist()
                cache.update(zip(part,cdfs,strict=True))
        remain=[]
        for i,v in zip(active,views,strict=True):
            u=generators[i].random()
            a=next((k for k,p in enumerate(cache[v][:-1]) if u<p),7)
            if not envs[i].step(a)[1]:
                remain.append(i)
        active=remain
    return [e.record() for e in envs]


def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    best=read(ARCHIVE/"success-inventory.json")["best"]
    untried=defaultdict(list)
    for tid,row in tasks.items():
        if tid not in best:
            untried[row["family"]].append(tid)
    ids=[]
    for fam,options in sorted(untried.items()):
        ids.extend(random.Random("E103-orientation-explore/"+fam).sample(sorted(options),8))
    assert len(set(ids))==80
    weights=PARENT/"weights.pt"
    spec=dict(weights=digest(weights),archive=digest(ARCHIVE/"success-inventory.json"),train=digest(FOLDER/"train.json"),ids=ids,
        source="Eight native training maps per family with zero observed wins in fixed archive, regardless of earlier attempt count.",
        arms="32 stochastic episodes per original map: 32 native orientations vs four episodes from each of eight dihedral transforms. Identical single frozen 25/100 Navigator, T=.25; same uniform stream per paired episode. No retries on dev. Every successful transformed tape mapped back and physically replayed on the unchanged native training map.",
        gate="Explore remaining 452 previously unsolved parents only if orientation arm physically finishes at least four of these 80 maps not solved by its 32-attempt native control, and finishes more distinct maps than control.",
        script=digest(Path(__file__)))
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    totals=Counter()
    by_family=defaultdict(Counter)
    consequences={}
    for tid in ids:
        source=tasks[tid]
        dest=OUT/"probe"/(tid+".json")
        if not dest.exists():
            native=collect(net,source,[f"E103-orient/{tid}/{i}" for i in range(32)])
            records=[]
            certified=[]
            for ori in range(8):
                mirror,turns=divmod(ori,4)
                row=transformed(source,turns,bool(mirror))
                assert shape(row["grid"])==source["geometry"] and "train" in source["name"]
                tapes=collect(net,row,[f"E103-orient/{tid}/{ori*4+j}" for j in range(4)])
                mapping=action_map(turns,bool(mirror))
                for j,tape in enumerate(tapes):
                    if ori==0:
                        assert all(tape[k]==v for k,v in native[j].items() if k!="name")
                    if tape["success"]:
                        native_env=course.CourseRide(source)
                        for k,cmd in enumerate(tape["commands"],1):
                            assert native_env.step(mapping.index(int(cmd)))[1]==(k==tape["steps"])
                        genuine=native_env.record()
                        for k in ("status","actual_return","shortest","bumps","steps","refuels","repairs"):
                            assert genuine[k]==tape[k]
                        certified.append(dict(orientation=ori,trial=j,native=genuine))
                records.extend(tapes)
            course.register(dest,dict(task=tid,control=native,oriented=records,certified=certified))
        result=read(dest)
        control=result["control"]
        oriented=result["oriented"]
        assert len(control)==len(oriented)==32
        wc=sum(r["success"] for r in control)
        wo=sum(r["success"] for r in oriented)
        assert wo==len(result["certified"])
        for c in (totals,by_family[source["family"]]):
            c.update(maps=1,control_solved=int(wc>0),oriented_solved=int(wo>0),both=int(wc>0 and wo>0),
                     control_only=int(wc>0 and wo==0),oriented_only=int(wc==0 and wo>0),
                     control_wins=wc,oriented_wins=wo,control_commands=sum(r["steps"] for r in control),
                     oriented_commands=sum(r["steps"] for r in oriented),verified_commands=sum(v["native"]["steps"] for v in result["certified"]))
        consequences[tid]=dict(family=source["family"],control_wins=wc,oriented_wins=wo,tape=digest(dest))
    gate=totals["oriented_only"]>=4 and totals["oriented_solved"]>totals["control_solved"]
    course.register(OUT/"probe-result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,by_family=by_family,
                   cases=consequences,expand=gate))
    print(dict(totals),"expand",gate,flush=True)


if __name__=="__main__":
    main()
