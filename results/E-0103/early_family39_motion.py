"""Отличить одинаковый счёт на разных весах от сохранения исходной политики без обновлений."""
from collections import Counter
import json
from pathlib import Path
import torch
from early_family39 import OUT as MATRIX, ORIGINS
from protocol import HERE, SEED, course, digest, read

OUT=HERE/"early-family39-motion"


def main():
    torch.set_num_threads(1)
    closed=read(MATRIX/"complete.json")
    sources=dict(ORIGINS,**{"early-scratch-control":HERE/"baselines"/f"scratch-{SEED}"})
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),matrix=digest(MATRIX/"complete.json"),
                    design="For every frozen early loss point compare exact parameter tensors and all 100 native "
                           "development command strings to the initialization. Count cumulative groups with mixed "
                           "terminal outcomes, only within-success differences, or exactly flat returns; preserve "
                           "accepted count and actual Adam steps separately. An unchanged score alone is not evidence "
                           "of parameter motion or unchanged behavior. Reuse existing authenticated trajectories."))
    refs={}
    previous={}
    reports=[]
    for r in closed["outcomes"]:
        origin=r["origin"]
        src=sources[origin]
        if origin not in refs:
            refs[origin]=torch.load(src/"weights.pt",map_location="cpu",weights_only=True)["state"]
            previous[origin]={q["name"]:q for q in read(src/"dev/rides.json")}
        ref=refs[origin]
        branch=HERE/"runs"/f"{r['method']}-g{r['group']}-{origin}-s{r['seed']}-leader-native-frontier"
        folder=branch/str(r["budget"])
        assert digest(folder/"summary.json")==r["receipt"] and digest(folder/"weights.pt")==r["weights"]
        state=torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)["state"]
        assert ref.keys()==state.keys()
        deltas={k:state[k].double()-v.double() for k,v in ref.items()}
        changes=sum(int(torch.count_nonzero(v)) for v in deltas.values())
        before=previous[origin]
        ds=Counter()
        for z in read(folder/"dev/rides.json"):
            p=before[z["name"]]
            ds.update(n=1,same_commands=z["commands"]==p["commands"],won=z["success"],
                      gained=z["success"] and not p["success"],lost=p["success"] and not z["success"])
        assert ds["n"]==100 and ds["won"]==r["dev"] and (changes or ds["same_commands"]==100)
        cnt=Counter()
        with (branch/"groups.jsonl").open(encoding="utf-8") as file:
            for _ in range(r["groups"]):
                group=json.loads(next(file))
                cnt.update(groups=1,mixed=0<group["wins"]<r["group"],length=group["wins"]==r["group"] and group["varying"],
                           constant=not group["varying"],accepted=group["accepted"])
            assert group["commands"]==r["commands"] and group["updates"]==r["updates"]
        assert cnt["groups"]==cnt["mixed"]+cnt["length"]+cnt["constant"]
        reports.append(dict(**r,changed_parameters=changes,L2=sum(float(v.square().sum()) for v in deltas.values())**.5,
                            max_parameter_change=max(float(v.abs().max()) for v in deltas.values()),dev_delta=ds,collection=cnt))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),points=reports))
    for r in reports:
        if r["origin"]=="early-online39" and r["group"]==16 and r["budget"]==1024:
            print(r["method"],r["dev"],r["updates"],r["changed_parameters"],r["dev_delta"]["same_commands"],r["collection"],flush=True)


if __name__=="__main__": main()
