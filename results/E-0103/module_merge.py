"""Выбор инициализации одного Navigator по учебным поездкам без ансамбля при выборе хода."""
from itertools import product
from pathlib import Path
import random
from unittest.mock import patch
import torch

from frontier_data import FOLDER
import leader_transfer
from measure import event, measure
from policy_impl import Navigator
from protocol import DEV, HERE, SEED, course, digest, read
from replay_leader import replay

OUT=HERE/"module-merge"
PARENTS=("grpo-g4-grpo-s95002-retry-16-groups","grpo-g4-grpo-s95002-retry-group-gradient","grpo-g4-grpo-s95002-family-fixed-r2")
OPTIONS="ABCM"
PURE=("AAA","BBB","CCC")


def register():
    parents=[HERE/"runs"/name/"131072" for name in PARENTS]
    weights=[digest(f/"weights.pt") for f in parents]
    assert [read(f/"dev-native-cpu-replay.json")["dev"] for f in parents]==[25,24,24]
    assert all(read(f/"dev-native-cpu-replay.json")["weights"]==w for f,w in zip(parents,weights,strict=True))
    data=read(FOLDER/"train.json")["native"]
    by_family={}
    for row in data:
        by_family.setdefault(row["family"],[]).append(row["task_id"])
    split={"fit":[],"selection":[]}
    for family,ids in sorted(by_family.items()):
        ids=random.Random("E103-merge-native/"+family).sample(sorted(ids),24)
        split["fit"].extend(ids[:12])
        split["selection"].extend(ids[12:])
    assert len(set(split["fit"]+split["selection"]))==240
    reg=dict(seed=SEED,parents=PARENTS,weights=weights,bank=digest(FOLDER/"train.json"),split=split,
        modules=["all three convolutions","first dense layer","output dense layer"],options=OPTIONS,
        M="Elementwise equal mean of three aligned tensors, float64 arithmetic then original dtype.",
        rule="64 frozen combinations on 120 native training maps; four best hybrids plus three pure parents on 120 disjoint native training maps. Rank by finishes, total true reward, then code. Only a hybrid strictly above best pure parent on BOTH splits can be evaluated on dev and transferred.",
        accounting="CUDA synthesis and train-only greedy evaluations; no gradient updates during module selection.",
        code=digest(Path(__file__)))
    course.register(OUT/"registration.json",reg)
    return parents,reg,{r["task_id"]:r for r in data}


def make_weights(net,folder,sources,code):
    states={}
    for key in sources[0]:
        if key.startswith("layers."):
            part=0
        elif key.startswith("head.0."):
            part=1
        elif key.startswith("head.2."):
            part=2
        else:
            raise ValueError(f"Unknown parameter {key}")
        owner=OPTIONS.index(code[part])
        x=sources[owner][key]
        states[key]=x
    net.load_state_dict(states)
    path=folder/"weights.pt"
    folder.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        course.trainer.freeze(net,path)
    frozen=torch.load(path,map_location="cuda",weights_only=True)["state"]
    assert all(torch.equal(x,frozen[k]) for k,x in states.items())
    return path


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"action-returns/complete.json").exists()
    parents,reg,rows=register()
    sources=[torch.load(f/"weights.pt",map_location="cuda",weights_only=True)["state"] for f in parents]
    assert all(list(s)==list(sources[0]) for s in sources)
    mean={}
    for k in sources[0]:
        a,b,c=(s[k] for s in sources)
        v=((a.double()+b.double()+c.double())/3).to(a.dtype)
        assert torch.equal(v.cpu(),((a.cpu().double()+b.cpu().double()+c.cpu().double())/3).to(a.dtype))
        mean[k]=v
    sources.append(mean)
    net=Navigator().cuda().eval()
    scores={}
    def evaluate(code,split):
        folder=OUT/"candidates"/code
        weights=make_weights(net,folder,sources,code)
        tasks=[rows[tid] for tid in reg["split"][split]]
        assert len(tasks)==120 and all("train" in r["name"] for r in tasks)
        target=folder/split
        with torch.inference_mode(),patch.object(course,"note",event):
            course.evaluate(net,tasks,target,weights)
        tape=read(target/"rides.json")
        planned=read(target/"plan.json")
        assert len(tape)==120 and set(planned["ids"])=={r["name"] for r in tape}=={r["name"] for r in tasks}
        assert planned["weights"]==digest(weights) and planned["greedy"]
        score=dict(wins=sum(r["success"] for r in tape),reward=sum(r["actual_return"] for r in tape),commands=sum(r["steps"] for r in tape),
                   weights=digest(weights),tape=digest(target/"rides.json"))
        scores.setdefault(code,{})[split]=score
    for parts in product(OPTIONS,repeat=3):
        evaluate("".join(parts),"fit")
    def rank(code,split):
        s=scores[code][split]
        return -s["wins"],-s["reward"],code
    top=sorted((code for code in scores if code not in PURE),key=lambda c:rank(c,"fit"))[:4]
    for code in [*PURE,*top]:
        evaluate(code,"selection")
    fit_best=max(scores[c]["fit"]["wins"] for c in PURE)
    select_best=max(scores[c]["selection"]["wins"] for c in PURE)
    eligible=[c for c in top if scores[c]["fit"]["wins"]>fit_best and scores[c]["selection"]["wins"]>select_best]
    code=min(eligible,key=lambda c:rank(c,"selection")) if eligible else None
    course.register(OUT/"train-result.json",dict(registration=digest(OUT/"registration.json"),scores=scores,top=top,
                    best_fit_parent=fit_best,best_selection_parent=select_best,selected=code))
    if code is None:
        course.register(OUT/"complete.json",dict(train=digest(OUT/"train-result.json"),reason="No hybrid exceeded both training controls"))
        return
    folder=OUT/"candidates"/code
    weights=make_weights(net,folder,sources,code)
    with torch.inference_mode():
        point=measure(net,weights,folder)
    point.update(config=dict(budget=0,origin="three frozen GRPO parents",modules=code),parents=reg["weights"])
    course.register(folder/"summary.json",point)
    torch.set_num_threads(1)
    with torch.inference_mode():
        proof=replay(folder)
    if point["dev"]>=50:
        assert proof["dev"]==point["dev"] and proof["n"]==100 and proof["bank"]==digest(DEV)
        course.register(HERE/"verified-target.json",dict(**proof,source="single Navigator from three GRPO snapshots",parent_weights=reg["weights"],folder=folder.relative_to(HERE).as_posix()))
        return
    nomination=dict(origin="modules",weights=digest(weights),parent=folder.relative_to(HERE).as_posix(),
                    variants=["grpo","llds"],group=32,device="cuda",seed=SEED,dev=point["dev"],stage=point["stage"],
                    train=digest(OUT/"train-result.json"),checked=digest(folder/"dev-native-cpu-replay.json"))
    course.register(OUT/"nomination.json",nomination)
    with patch.object(leader_transfer,"ORIGIN","modules"),patch.object(leader_transfer,"OUT",OUT/"transfer"),patch.object(leader_transfer,"PARENT",folder),patch.object(leader_transfer,"nominate",return_value=nomination):
        leader_transfer.main()
    if not (HERE/"verified-target.json").exists():
        course.register(OUT/"complete.json",dict(train=digest(OUT/"train-result.json"),online=digest(OUT/"transfer/complete.json")))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
