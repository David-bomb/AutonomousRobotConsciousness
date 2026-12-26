import argparse
from collections import Counter
import torch
from common import append,DEV,dump,level,model,read,REF,RUN,sha,start
from episodes import drive
from policy_impl import Policy


def evaluate(out,net,tag,ref,initial):
    family = {}
    pairs = []
    for row in read(DEV):
        r,_ = drive(out,tag+"-"+row["name"],level(row),actor=Policy(net))
        previous = ref[row["name"]]
        first = next((i for i,(l,k) in enumerate(zip(r["moves"],previous["moves"])) if l!=k),None)
        if first is None:
            assert r["moves"]==previous["moves"] and r["status"]==previous["status"]
        if initial:
            assert all(previous[k]==r[k] for k in ("moves","steps","status","refuels","repairs"))
        projected = {k:r[k] for k in ("name","status","success","steps","moves","refuels","repairs","active","changed")}
        projected["family"] = row["family"]
        append(out/f"{tag}.jsonl",projected)
        c = family.setdefault(row["family"],Counter())
        delta = r["success"]-previous["success"]
        c.update(maps=1,wins=r["success"],successful_steps=r["success"]*r["steps"],commands=r["steps"],
                 different=int(first is not None),gained=int(delta>0),lost=int(delta<0),**{r["status"]:1})
        pairs.append(dict(name=r["name"],first_difference=first,left=r["status"],right=previous["status"]))
    overall = {key:sum(c[key] for c in family.values()) for key in set().union(*family.values())}
    summary = dict(by_family=family,overall=overall,pairs=pairs)
    dump(out/f"{tag}-summary.json",summary)
    return overall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("ST69-00","ST69-DEV"))
    phase = parser.parse_args().phase
    out = start(phase)
    net = model()
    ref = {r["name"]:r for r in read(REF)}
    if phase=="ST69-00":
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(out,net,"initial",ref,True)
        return
    ranks = []
    for b in (8,16,24):
        for arm in ("integral","single"):
            tag = f"{arm}-{b:02}"
            weights = RUN/"ST69-T"/f"{tag}.pt"
            net.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"))
            overall = evaluate(out,net,tag,ref,False)
            ranks.append((-overall["wins"],overall["successful_steps"],b,arm!="integral",arm,sha(weights)))
    def selected(rank):
        neg,length,b,_,arm,digest = rank
        return dict(arm=arm,batch=b,score=-neg,successful_steps=length,weight_sha256=digest)
    dump(out/"selection.json",dict(chosen=selected(min(ranks)),
         per_arm={a:selected(min(r for r in ranks if r[4]==a)) for a in ("integral","single")}))


if __name__=="__main__":
    main()
