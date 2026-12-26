"""Синтезировать одного Navigator из родственных онлайн-снимков с разными учебными банками."""
from itertools import combinations
from pathlib import Path
import random

import torch

from frontier_data import FOLDER
import measure
from policy_impl import Navigator
from protocol import DEV, HERE, course, digest, read
from replay_leader import replay
from retry_candidates import rides

OUT=HERE/"elite-weight-merge"
PARENTS={
    "A":"grpo-g4-elite-warm-s95002-elite-transfer/65536",
    "B":"grpo-g4-elite-size-500-s95002-elite-transfer/16384",
    "C":"grpo-g4-elite-size-500-s95002-elite-transfer/65536",
    "D":"grpo-g4-elite-size-573-s95002-elite-transfer/65536",
}


def register():
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    old=read(HERE/"module-merge/registration.json")["split"]
    leave=set(old["fit"]+old["selection"])
    split={"fit":[],"selection":[]}
    for family in sorted({r["family"] for r in rows.values()}):
        tids=sorted(t for t,r in rows.items() if t not in leave and r["family"]==family)
        deck=random.Random("E103-elite-merge/"+family).sample(tids,24)
        split["fit"].extend(deck[:12])
        split["selection"].extend(deck[12:])
    assert len(set(split["fit"]+split["selection"]))==240 and leave.isdisjoint(split["fit"]+split["selection"])
    p=PARENTS.keys()
    ops={k:[k]*3 for k in p}
    all4="ABCD"
    ops["equal-all"]=[all4]*3
    for x,y in combinations(p,2):
        ops["half-"+x+y]=[x+y]*3
    for k in p:
        for i in range(3):
            v=[all4]*3
            v[i]=k
            ops[f"block-{i}-{k}"]=v
    weights={k:digest(HERE/"runs"/f/"weights.pt") for k,f in PARENTS.items()}
    spec=dict(driver=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),parents=PARENTS,weights=weights,
              split=split,variants=ops,modules=["all convs","hidden dense","output dense"],
              design="Same 25/100 ancestor, one branch from the initial 428-map training archive and three online checkpoints from the expanded 500/573-map comparison. Each candidate is a single ordinary Navigator. Weights averaged in float64 on CUDA and recast; verify exact CPU arithmetic. No optimizer or example-dependent routing during synthesis.",
              rule="All 23 candidates on the first new 120 native training maps. Four pure parents and the four best mixtures by finish count, native return, then fewer commands on 120 different maps. A mixture must at least match the strongest pure result on each split and exceed the best pure result on at least one of the two splits. Nominate one by second split, then first. One frozen dev/stage measurement only after nomination, plus independent CPU reproduction. If it misses the target, transfer to fresh GRPO and LLDS.")
    course.register(OUT/"registration.json",spec)
    return rows,spec


def network(parts,states):
    combined={}
    for name in states["A"]:
        part=0 if name.startswith("layers.") else 1 if name.startswith("head.0.") else 2
        assert part!=2 or name.startswith("head.2.")
        values=[states[k][name] for k in parts[part]]
        gpu=torch.stack([s.to(device="cuda",dtype=torch.float64) for s in values]).mean(0).to(device="cpu",dtype=values[0].dtype)
        assert torch.equal(gpu,torch.stack([s.double() for s in values]).mean(0).to(values[0].dtype))
        combined[name]=gpu
    net=Navigator().eval()
    net.load_state_dict(combined)
    return net


@torch.inference_mode()
def main():
    if (HERE/"verified-target.json").exists() or (OUT/"screen.json").exists():
        return
    torch.set_num_threads(1)
    rows,spec=register()
    states={}
    for k,f in PARENTS.items():
        root=HERE/"runs"/f
        proof=replay(root)
        assert proof["weights"]==spec["weights"][k] and proof["n"]==100 and proof["all_records_equal"]
        states[k]=torch.load(root/"weights.pt",map_location="cpu",weights_only=True)["state"]
    def evaluate(k,split):
        path=OUT/"candidates"/k
        target=path/(split+".json")
        weights=path/"weights.pt"
        net=network(spec["variants"][k],states)
        path.mkdir(parents=True,exist_ok=True)
        if not weights.exists():
            course.trainer.freeze(net,weights)
        frozen=torch.load(weights,map_location="cpu",weights_only=True)["state"]
        assert all(torch.equal(v,frozen[key]) for key,v in net.state_dict().items())
        tasks=[rows[tid] for tid in spec["split"][split]]
        assert all("train" in r["name"] for r in tasks)
        if not target.exists():
            records=[r for i in range(0,len(tasks),20) for r in rides(net,tasks[i:i+20],0.,103310)]
            course.register(target,records)
        records=read(target)
        assert [r["name"] for r in tasks]==[r["name"] for r in records]
        return dict(wins=sum(r["success"] for r in records),reward=sum(r["actual_return"] for r in records),
                    commands=sum(r["steps"] for r in records),tape=digest(target),weights=digest(weights))
    def rank(d):
        return d["wins"],d["reward"],-d["commands"]
    fit={}
    for k in spec["variants"]:
        if (HERE/"verified-target.json").exists(): return
        fit[k]=evaluate(k,"fit")
    top=sorted((k for k in fit if k not in PARENTS),key=lambda k:rank(fit[k]),reverse=True)[:4]
    selection={}
    for k in [*PARENTS,*top]:
        if (HERE/"verified-target.json").exists(): return
        selection[k]=evaluate(k,"selection")
    x=max(fit[k]["wins"] for k in PARENTS)
    y=max(selection[k]["wins"] for k in PARENTS)
    qualified=[k for k in top if fit[k]["wins"]>=x and selection[k]["wins"]>=y and fit[k]["wins"]+selection[k]["wins"]>x+y]
    winner=max(qualified,key=lambda k:(rank(selection[k]),rank(fit[k]))) if qualified else None
    result=dict(registration=digest(OUT/"registration.json"),fit=fit,selection=selection,best_fit_parent=x,
                best_confirm_parent=y,top=top,winner=winner)
    course.register(OUT/"training-selection.json",result)
    if winner:
        folder=OUT/"candidates"/winner
        path=folder/"weights.pt"
        net=network(spec["variants"][winner],states).cuda()
        point=measure.measure(net,path,folder)
        point.update(config=dict(budget=0,origin="trained GRPO snapshots",modules=winner))
        course.register(folder/"summary.json",point)
        proof=replay(folder)
        assert proof["dev"]==point["dev"] and proof["bank"]==digest(DEV)
        if point["dev"]>=50:
            course.register(HERE/"verified-target.json",dict(**proof,source="one Navigator synthesized from four online GRPO checkpoints",
                            parent_weights=spec["weights"],folder=folder.relative_to(HERE).as_posix()))
        result.update(dev=point["dev"],stage=point["stage"],weights=proof["weights"],replay=digest(folder/"dev-native-cpu-replay.json"))
    course.register(OUT/"screen.json",result)
    print("New family weight synthesis",winner, x,y,[(k,fit[k]["wins"],selection[k]["wins"]) for k in selection],result.get("dev"),flush=True)


if __name__=="__main__":
    main()
