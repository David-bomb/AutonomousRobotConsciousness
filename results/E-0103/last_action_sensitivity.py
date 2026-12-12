"""Проверить вклад направления предыдущей команды на исходных учебных заездах."""
from pathlib import Path
import torch

from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides

OUT=HERE/"previous-action-sensitivity"
SCALES=(1.,0.,.25,.5,.75,1.25)


def version(frozen,scale):
    net=Navigator().eval()
    net.load_state_dict(frozen)
    if scale==1: return net
    with torch.no_grad():
        weight=net.head[0].weight
        start=weight.shape[1]-83+71
        w=weight[:,start:start+8].double()
        center=w.mean(1,keepdim=True)
        weight[:,start:start+8]=(center+scale*(w-center)).to(weight.dtype)
        assert torch.allclose(weight[:,start:start+8].double().mean(1),center[:,0],atol=2e-8,rtol=1e-6)
        assert torch.equal(weight[:,:start],frozen["head.0.weight"][:,:start])
        assert torch.equal(weight[:,start+8:],frozen["head.0.weight"][:,start+8:])
        assert all(torch.equal(v,frozen[k]) for k,v in net.state_dict().items() if k!="head.0.weight")
    return net


def main():
    torch.set_num_threads(1)
    source=PARENT/"weights.pt"
    proof=read(PARENT/"dev-native-cpu-replay.json")
    assert proof["dev"]==34 and proof["weights"]==digest(source)
    split=read(HERE/"elite-weight-merge/registration.json")["split"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    assert len(set(split["fit"]+split["selection"]))==240 and all(t in tasks for rows in split.values() for t in rows)
    spec=dict(code=digest(Path(__file__)),weights=proof["weights"],bank=digest(FOLDER/"train.json"),split=split,scales=SCALES,
              design="The turn audit found 97% agreement with straight moves and 56% on turns without a wall ahead, motivating a training-only sensitivity study. Each candidate is the same Navigator with the same full BlindView. Center the eight last-command input columns of the hidden linear layer on their mean and scale only their differences. Leave the no-previous-action column, moved flag, all other weights and the average previous-command contribution untouched. No optimizer in this diagnostic. Rank all six scales on the 120-map balanced fit panel by completion, total return, lower bumps, closeness to 1. Confirm only the best non-unit scale and exact original on the other 120 train maps. Require at least 5 extra finishes in each panel before nominating a changed initializer for independent native GRPO; otherwise close. No stage or dev screening.")
    course.register(OUT/"registration.json",spec)
    source_state=torch.load(source,map_location="cpu",weights_only=True)["state"]
    def evaluate(scale,tag):
        rows=[tasks[t] for t in split[tag]]
        net=version(source_state,scale)
        folder=OUT/f"scale-{scale}"/tag
        all_rides=[]
        for i in range(0,len(rows),20):
            if (HERE/"verified-target.json").exists(): return None
            file=folder/f"{i:03d}.json"
            target=rows[i:i+20]
            if not file.exists(): course.register(file,rides(net,target,0.,SEED))
            r=read(file)
            assert [v["name"] for v in r]==[v["name"] for v in target]
            if scale==1.:
                for tid,record in zip(split[tag][i:i+20],r,strict=True):
                    assert record==read(HERE/"achieved34-train/cases"/(tid+".json"))["greedy"]
            all_rides.extend(r)
        return dict(wins=sum(r["success"] for r in all_rides),return_sum=sum(r["actual_return"] for r in all_rides),
                    bumps=sum(r["bumps"] for r in all_rides),commands=sum(r["steps"] for r in all_rides),n=len(all_rides))
    fit={}
    for scale in SCALES:
        fit[str(scale)]=evaluate(scale,"fit")
        if fit[str(scale)] is None: return
    def rank(scale):
        d=fit[str(scale)]
        return d["wins"],d["return_sum"],-d["bumps"],-abs(scale-1)
    best=max((s for s in SCALES if s!=1),key=rank)
    selection={str(s):evaluate(s,"selection") for s in (1.,best)}
    if any(v is None for v in selection.values()): return
    eligible=all(data[str(best)]["wins"]>=data["1.0"]["wins"]+5 for data in (fit,selection))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),fit=fit,selection=selection,best=best,eligible=eligible))
    print("Prior action direction",[(k,v["wins"]) for k,v in fit.items()],[(k,v["wins"]) for k,v in selection.items()],eligible,flush=True)


if __name__=="__main__": main()
