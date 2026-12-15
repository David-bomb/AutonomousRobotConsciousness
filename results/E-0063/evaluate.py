import argparse
from collections import Counter
import json
import torch

from common import append,DEV,dump,model,read,REF,RUN,sha,start
from episodes import episode
from metrics import metrics


def compare(records,ref):
    groups = {}
    pairs = []
    for r in records:
        old = ref[r["name"]]
        first = next((i for i,(a,b) in enumerate(zip(r["moves"],old["moves"])) if a!=b),None)
        if first is None:
            assert r["moves"]==old["moves"] and r["status"]==old["status"]
        win = r["success"]
        delta = win-old["success"]
        pairs.append(dict(name=r["name"],first_difference=first,left=r["status"],right=old["status"]))
        c = groups.setdefault(r["family"],Counter())
        c.update(maps=1,wins=win,successful_steps=r["steps"]*win,gained=int(delta>0),lost=int(delta<0),
                 different=int(first is not None),reward_sum=r["reward"],**{r["status"]:1})
    return dict(by_family=groups,overall={k:sum(c[k] for c in groups.values()) for k in set().union(*groups.values())},pairs=pairs)


def evaluate(out,net,mode,tag,ref,warm):
    records = []
    for row in read(DEV):
        r,_ = episode(row,net,mode,measure=True,verify_initial=warm)
        append(out/f"{tag}.jsonl",r)
        if mode=="off":
            assert all(ref[r["name"]][k]==r[k] for k in ("moves","steps","status","refuels","repairs"))
        records.append(r)
    dump(out/f"{tag}-vs-g05.json",compare(records,ref))
    if mode!="off":
        dump(out/f"{tag}-signs.json",metrics(records))
        for r in records:
            append(out/f"{tag}-per-map.jsonl",dict(name=r["name"],metrics=metrics([r]).get("all",{})))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("IV02","IV04"))
    phase = parser.parse_args().phase
    out = start(phase,63003)
    net = model()
    refs = {r["name"]:r for r in read(REF)}
    if phase=="IV02":
        weights = RUN/"IV01/initial.pt"
        assert sha(weights)==json.loads((RUN/"IV01/behavior.json").read_bytes())["weights_sha256"]
        net.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"))
        evaluate(out,net,"off","g05",refs,True)
        prior = evaluate(out,net,"prior","prior",refs,True)
        cond = evaluate(out,net,"conditional","conditional",refs,True)
        dump(out/"conditional-vs-prior.json",compare(cond,{r["name"]:r for r in prior}))
    else:
        control = {r["name"]:r for r in read(RUN/"IV02/conditional.jsonl")}
        ranking = []
        for n in (8,16,24):
            weights = RUN/"IV03t"/f"step-{n:02}.pt"
            net.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"))
            records = evaluate(out,net,"conditional",f"rl-{n:02}",refs,False)
            paired = compare(records,control)
            dump(out/f"rl-{n:02}-vs-initial.json",paired)
            ranking.append((-paired["overall"]["wins"],paired["overall"]["successful_steps"],n,sha(weights)))
        score,length,n,weight_sha = min(ranking)
        dump(out/"selection.json",dict(batch=n,score=-score,successful_steps=length,weight_sha256=weight_sha))


if __name__=="__main__":
    main()
